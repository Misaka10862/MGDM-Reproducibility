"""Fit a training-only element classifier and combine it with MGDM's sampled labels."""

import argparse
import json
from pathlib import Path

from easydict import EasyDict
import numpy as np
from scipy.spatial.distance import cdist
import torch
from torch import nn

from reproduction.evaluate import write_json
from reproduction.sample import CROSSDOCKED_ELEMENTS, save_samples, sha256
from reproduction.train import training_validation_split
from utils.datasets import get_dataset


LIGAND_SHELLS = np.asarray([1.15, 1.35, 1.55, 1.8, 2.2, 2.8, 3.5, 4.5, 6.0])
PROTEIN_SHELLS = np.asarray([2.5, 3.5, 4.5])
PROTEIN_ELEMENTS = (6, 7, 8, 16)


def local_geometry(positions, protein, protein_elements):
    n = len(positions)
    internal = cdist(positions, positions)
    np.fill_diagonal(internal, np.inf)
    closest = np.sort(internal, axis=1)[:, :6]
    closest = np.pad(closest, ((0, 0), (0, 6 - closest.shape[1])), constant_values=np.inf)
    shells = (internal[:, :, None] < LIGAND_SHELLS).sum(axis=1)
    external = cdist(positions, protein)
    nearest = []
    composition = []
    for number in PROTEIN_ELEMENTS:
        channel = external[:, protein_elements == number]
        nearest.append(channel.min(axis=1) if channel.shape[1] else np.full(n, 8.0))
        composition.append((channel[:, :, None] < PROTEIN_SHELLS).sum(axis=1))
    radius = np.linalg.norm(positions - positions.mean(axis=0), axis=1)
    return np.column_stack((
        closest.clip(max=6), shells, np.stack(nearest, axis=1).clip(max=8),
        *composition, radius, np.full(n, np.log1p(n)),
    )).astype(np.float32)


def classifier(dimensions):
    return nn.Sequential(
        nn.Linear(dimensions, 96), nn.SiLU(),
        nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, len(CROSSDOCKED_ELEMENTS)),
    )


def get_members(args):
    return get_dataset(EasyDict(
        type="pl", name="crossdock", path=str(args.data_root), split=str(args.split),
    ))


def training_matrix(dataset, indices, rng, jitter):
    inputs, labels = [], []
    enc = {label: i for i, label in enumerate(CROSSDOCKED_ELEMENTS)}
    for i in indices:
        item = dataset[int(i)]
        pos = item.ligand_pos.numpy()
        if jitter:
            pos = pos + rng.normal(0, jitter, size=pos.shape)
        x = local_geometry(pos, item.protein_pos.numpy(), item.protein_element.numpy())
        y = np.asarray([enc.get(int(el), -1) for el in item.ligand_element])
        accepted = y >= 0
        inputs.append(x[accepted])
        labels.append(y[accepted])
    return torch.from_numpy(np.concatenate(inputs)), torch.from_numpy(np.concatenate(labels))


def fit(args):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dataset, splits = get_members(args)
    train, validation = training_validation_split(dataset, splits["train"].indices, 512, args.seed)
    indices = rng.choice(train, min(args.complexes, len(train)), replace=False)
    x, y = training_matrix(dataset, indices, rng, jitter=0.10)
    x_val, y_val = training_matrix(dataset, validation, rng, jitter=0.0)
    mean = x.mean(dim=0)
    scale = x.std(dim=0).clamp_min(1e-3)
    x, x_val = (x - mean) / scale, (x_val - mean) / scale
    model = classifier(x.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    best_loss = float("inf")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    print(f"Fitting on {len(y):,} atoms from {len(indices):,} training complexes", flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in torch.randperm(len(y)).split(2048):
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(x[batch]), y[batch])
            loss.backward()
            opt.step()
        model.eval()
        with torch.inference_mode():
            logits = torch.cat([model(z) for z in x_val.split(4096)])
            val_loss = nn.functional.cross_entropy(logits, y_val).item()
            probs = logits.softmax(dim=1).mean(dim=0).tolist()
            accuracy = (logits.argmax(dim=1) == y_val).float().mean().item()
        print({"epoch": epoch, "val_loss": val_loss, "val_accuracy": accuracy, "mean_probabilities": probs}, flush=True)
        if val_loss < best_loss:
            best_loss = val_loss
            staging = args.output.with_suffix(".tmp")
            torch.save({
                "model": model.state_dict(), "mean": mean, "scale": scale,
                "elements": list(CROSSDOCKED_ELEMENTS), "seed": args.seed, "epoch": epoch,
                "train_split_sha256": sha256(args.split), "train_atoms": len(y),
            }, staging)
            staging.replace(args.output)


@torch.inference_mode()
def apply(args):
    original = json.loads((args.samples / "manifest.json").read_text(encoding="utf-8"))
    state = torch.load(args.element_checkpoint, map_location="cpu", weights_only=True)
    if original["settings"]["atom_numbers"] != state["elements"]:
        raise ValueError("Element vocabularies must agree")
    if original["settings"]["split_sha256"] != sha256(args.split):
        raise ValueError("The provided split does not match the sample manifest")
    model = classifier(len(state["mean"]))
    model.load_state_dict(state["model"])
    model.eval()
    _, splits = get_members(args)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {
        **original,
        "settings": {
            **original["settings"], "element_model_sha256": sha256(args.element_checkpoint),
            "geometry_element_weight": args.weight,
        },
    }
    manifest_path = args.output / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Existing samples use different element-model settings")
    write_json(manifest_path, manifest)

    for index, pocket in enumerate(splits["test"]):
        source, output = args.samples / f"{index:03d}.npz", args.output / f"{index:03d}.npz"
        if not source.is_file():
            raise FileNotFoundError(source)
        if output.exists():
            continue
        with np.load(source, allow_pickle=False) as raw:
            counts, coords, labels = raw["counts"], raw["positions"], raw["categories"].copy()
        before = labels.copy()
        rng = np.random.default_rng(original["settings"]["seed"] + index)
        offset = 0
        for count in counts:
            end = offset + int(count)
            positions, previous = coords[offset:end], labels[offset:end]
            if np.isfinite(positions).all() and (previous >= 0).all():
                x = torch.from_numpy(local_geometry(positions, pocket.protein_pos.numpy(), pocket.protein_element.numpy()))
                logits = model((x - state["mean"]) / state["scale"])
                probabilities = args.weight * logits.softmax(dim=1).numpy()
                probabilities[np.arange(len(positions)), previous] += 1 - args.weight
                previous[:] = (rng.random((len(positions), 1)) > probabilities.cumsum(axis=1)).sum(axis=1).clip(max=len(CROSSDOCKED_ELEMENTS) - 1)
            offset = end
        save_samples(output, counts, coords, labels)
        print(f"Pocket {index + 1}: {int((before != labels).sum())} element assignments updated", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("fit")
    training.add_argument("--complexes", type=int, default=8000)
    training.add_argument("--epochs", type=int, default=12)
    training.add_argument("--seed", type=int, default=2024)
    sampling = commands.add_parser("apply")
    sampling.add_argument("--samples", type=Path, required=True)
    sampling.add_argument("--element-checkpoint", type=Path, required=True)
    sampling.add_argument("--weight", type=float, default=0.75)
    for command in (training, sampling):
        command.add_argument("--data-root", type=Path, required=True)
        command.add_argument("--split", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.command == "fit":
        fit(args)
    else:
        if not 0 <= args.weight <= 1:
            parser.error("Weight must be between zero and one")
        apply(args)


if __name__ == "__main__":
    main()
