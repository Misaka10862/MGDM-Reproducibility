"""Train MGDM using a validation subset drawn exclusively from the training split."""

import argparse
import hashlib
import json
from math import ceil
from pathlib import Path
import time

from easydict import EasyDict
import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader
import yaml

from models.epsnet import get_model
from utils.common import get_optimizer, get_scheduler
from utils.data import FOLLOW_BATCH_DPM
from utils.datasets import get_dataset
from utils.misc import seed_all
from utils.transforms import Compose, CountNodesPerGraph, FeaturizeLigandAtom, FeaturizeProteinAtom, GetAdj


def training_validation_split(dataset, train_ids, size, seed):
    groups = {}
    train_ids = set(train_ids)
    for (protein_name, _), index in dataset.name2id.items():
        if index in train_ids:
            groups.setdefault(Path(protein_name).parts[0], []).append(index)

    names = sorted(groups)
    generator = torch.Generator().manual_seed(seed)
    validation = []
    for i in torch.randperm(len(names), generator=generator).tolist():
        validation.extend(sorted(groups[names[i]]))
        if len(validation) >= size:
            break
    held_out = set(validation)
    train = sorted(train_ids - held_out)
    if not train or len(validation) < size:
        raise ValueError("Validation requires training examples from multiple pocket groups")
    validation = [validation[i] for i in torch.randperm(len(validation), generator=generator)[:size].tolist()]
    return train, validation


def make_loader(dataset, indices, batch_size, seed, workers, pin_memory):
    worker_options = {"multiprocessing_context": "spawn"} if workers else {}
    return DataLoader(
        Subset(dataset, indices),
        batch_size=batch_size,
        follow_batch=FOLLOW_BATCH_DPM,
        exclude_keys=["ligand_nbh_list", "ligand_edge_index", "ligand_edge_type"],
        generator=torch.Generator().manual_seed(seed),
        num_workers=workers,
        pin_memory=pin_memory,
        **worker_options,
    )


def model_loss(model, batch, device, bf16):
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
        losses = model(
            batch.to(device, non_blocking=True), return_unreduced_loss=True,
            extend_order=False, extend_radius=False,
        )
    total, position, _, atom, *_ = losses
    return total.float(), position.float(), atom.float()


def update_model(model, batch, optimizer, device, bf16, max_norm):
    precision_modes = (True, False) if bf16 else (False,)
    for attempt, mixed_precision in enumerate(precision_modes):
        optimizer.zero_grad(set_to_none=True)
        total, position, atom = model_loss(model, batch, device, mixed_precision)
        loss = total.mean()
        loss.backward()
        grad = clip_grad_norm_(model.parameters(), max_norm)
        if torch.isfinite(loss) & torch.isfinite(grad):
            optimizer.step()
            return loss, position, atom, grad, attempt
    raise FloatingPointError(f"Non-finite update on pockets {batch.protein_filename}")


@torch.no_grad()
def validate(model, loader, device, bf16, seed):
    model.eval()
    total_sum = position_sum = atom_sum = count = 0
    cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(seed)
        for batch in loader:
            total, position, atom = model_loss(model, batch, device, bf16)
            total_sum += total.sum().item()
            position_sum += position.sum().item()
            atom_sum += atom.sum().item()
            count += total.numel()
    return {"val_loss": total_sum / count, "val_position_loss": position_sum / count, "val_atom_loss": atom_sum / count}


def save_checkpoint(path, state):
    staging = path.with_suffix(".tmp")
    torch.save(state, staging)
    staging.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/crossdock_epoch.yml"))
    parser.add_argument("--data-root", type=Path, required=True, help="Directory containing index.pkl and pocket files")
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, required=True)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--val-size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--prepare-workers", type=int, default=12)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--bf16", action="store_true")
    checkpoints = parser.add_mutually_exclusive_group()
    checkpoints.add_argument("--resume", type=Path)
    checkpoints.add_argument("--initialize", type=Path, help="Load model weights into a new experiment")
    parser.add_argument("--atom-loss-weight", type=float)
    parser.add_argument("--atom-ce-weight", type=float)
    parser.add_argument("--covalent-loss-weight", type=float)
    args = parser.parse_args()
    if min(args.max_steps, args.eval_every, args.val_size, args.prepare_workers) < 1:
        parser.error("Step counts, validation size, and prepare workers must be positive")

    raw_config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    raw_config["dataset"].update(path=str(args.data_root.resolve()), split=str(args.split.resolve()))
    if args.batch_size is not None:
        raw_config["train"]["batch_size"] = args.batch_size
    if args.learning_rate is not None:
        raw_config["train"]["optimizer"]["lr"] = args.learning_rate
    for key in ("atom_loss_weight", "atom_ce_weight", "covalent_loss_weight"):
        value = getattr(args, key)
        if value is not None:
            if value < 0:
                parser.error(f"{key} must be nonnegative")
            raw_config["model"]["node_loss_weight" if key == "atom_loss_weight" else key] = value
    raw_config["reproduction"] = {"val_size": args.val_size, "bf16": args.bf16, "eval_every": args.eval_every}
    if args.initialize:
        with args.initialize.open("rb") as stream:
            raw_config["reproduction"]["initial_weights_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    config = EasyDict(raw_config)
    seed = config.train.seed
    batch_size = config.train.batch_size
    if batch_size < 1:
        parser.error("Batch size must be positive")
    device = torch.device(args.device)
    if args.bf16 and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        parser.error("BF16 requires a GPU with native BF16 support")
    pin_memory = device.type == "cuda"
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    seed_all(seed)

    args.run_dir.mkdir(parents=True, exist_ok=True)
    if (args.run_dir / "last.pt").exists() and args.resume is None:
        parser.error("This run already has a checkpoint. Supply --resume or choose another run directory.")
    transforms = [
        FeaturizeProteinAtom(config.dataset.name, pocket=True),
        FeaturizeLigandAtom(config.dataset.name, pocket=True),
        CountNodesPerGraph(),
    ]
    if config.model.get("position_process") != "vp":
        transforms.append(GetAdj(protein_edges=False, preserve_bonds=bool(config.model.get("covalent_loss_weight"))))
    transform = Compose(transforms)
    dataset, subsets = get_dataset(config.dataset, transform=transform, prepare_workers=args.prepare_workers)
    if set(subsets["train"].indices) & set(subsets["test"].indices):
        raise ValueError("CrossDocked training and test records overlap")
    train_ids, val_ids = training_validation_split(dataset, subsets["train"].indices, args.val_size, seed)
    val_loader = make_loader(dataset, val_ids, batch_size, seed, 0, pin_memory)
    print(f"Train {len(train_ids):,} | validation {len(val_ids):,} | official test {len(subsets['test']):,}", flush=True)

    model = get_model(config.model).to(device)
    optimizer = get_optimizer(config.train.optimizer, model)
    scheduler = get_scheduler(config.train.scheduler, optimizer)
    step, best = 0, float("inf")
    if args.initialize:
        initial = torch.load(args.initialize, map_location="cpu", weights_only=True)
        model.load_state_dict(initial["model"])
        print(f"Initialized model weights from source step {initial['step']}", flush=True)
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        initial_hash = checkpoint["config"]["reproduction"].get("initial_weights_sha256")
        if initial_hash is not None:
            raw_config["reproduction"]["initial_weights_sha256"] = initial_hash
        if checkpoint["config"] != raw_config:
            raise ValueError("Resume requires the same dataset and training settings")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        step, best = checkpoint["step"], checkpoint["best_val_loss"]
        torch.set_rng_state(checkpoint["torch_rng"])
        if pin_memory:
            torch.cuda.set_rng_state(checkpoint["cuda_rng"], device)
        print(f"Resumed from step {step}", flush=True)
    args.run_dir.joinpath("config.yml").write_text(yaml.safe_dump(raw_config), encoding="utf-8")

    started = time.monotonic()
    batches_per_epoch = ceil(len(train_ids) / batch_size)
    with args.run_dir.joinpath("history.jsonl").open("a", buffering=1, encoding="utf-8") as history:
        while step < args.max_steps:
            epoch, offset = divmod(step, batches_per_epoch)
            epoch_seed = seed + epoch
            permutation = torch.randperm(len(train_ids), generator=torch.Generator().manual_seed(epoch_seed))
            order = [train_ids[i] for i in permutation[offset * batch_size:].tolist()]
            loader = make_loader(dataset, order, batch_size, epoch_seed, args.workers, pin_memory)
            for batch in loader:
                model.train()
                loss, position, atom, grad, retry = update_model(
                    model, batch, optimizer, device, args.bf16, config.train.max_grad_norm,
                )
                step += 1
                if step == 1 or step % 25 == 0 or step == args.max_steps or retry:
                    row = {
                        "step": step, "loss": loss.item(), "position_loss": position.mean().item(),
                        "atom_loss": atom.mean().item(), "grad_norm": grad.item(),
                        "lr": optimizer.param_groups[0]["lr"], "seconds": round(time.monotonic() - started, 2),
                    }
                    if retry:
                        row["float32_retry"] = True
                    history.write(json.dumps(row, allow_nan=False) + "\n")
                    print(row, flush=True)
                if step % args.eval_every == 0 or step == args.max_steps:
                    metrics = validate(model, val_loader, device, args.bf16, seed + 1)
                    current = metrics["val_loss"]
                    if config.train.scheduler.type == "plateau":
                        scheduler.step(current)
                    else:
                        scheduler.step()
                    improved = current < best
                    best = min(current, best)
                    state = {
                        "config": raw_config, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(), "step": step, "best_val_loss": best,
                        "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(device) if pin_memory else None,
                    }
                    save_checkpoint(args.run_dir / "last.pt", state)
                    if improved:
                        save_checkpoint(args.run_dir / "best.pt", state)
                    history.write(json.dumps({"step": step, **metrics}, allow_nan=False) + "\n")
                    print({"step": step, **metrics}, flush=True)
                if step == args.max_steps:
                    break


if __name__ == "__main__":
    main()
