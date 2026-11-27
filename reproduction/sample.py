"""Generate and retain every attempted ligand for an official CrossDocked pocket."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

from easydict import EasyDict
import numpy as np
import torch
from torch_geometric.data import Batch

from models.epsnet import get_model
from utils.data import FOLLOW_BATCH, ProteinLigandData
from utils.datasets import get_dataset
from utils.misc import seed_all
from utils.transforms import FeaturizeLigandAtom, FeaturizeProteinAtom


# The released CrossDocked reconstruction decodes the first eight channels.
CROSSDOCKED_ELEMENTS = (1, 6, 7, 8, 9, 15, 16, 17)


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fit_size_prior(train, seed):
    generator = np.random.default_rng(seed)
    selection = generator.choice(len(train), size=min(10_000, len(train)), replace=False)
    atom_counts = []
    radii = []
    for index in selection:
        item = train[int(index)]
        atom_counts.append((item.protein_element.numel(), item.ligand_element.numel()))
        relative = item.ligand_pos - item.protein_pos.mean(dim=0)
        radii.append(float(relative.norm(dim=1).max()))
    counts = np.asarray(atom_counts)
    radii = np.asarray(radii)
    cutoffs = np.unique(np.quantile(counts[:, 0], [0.2, 0.4, 0.6, 0.8]).astype(int))
    bins = np.searchsorted(cutoffs, counts[:, 0], side="right")
    groups = []
    example_indices = []
    position_radii = []
    for group in range(len(cutoffs) + 1):
        mask = bins == group
        if not mask.any():
            mask = np.ones(len(bins), dtype=bool)
        groups.append(counts[mask, 1].tolist())
        example_indices.append(selection[mask].tolist())
        position_radii.append(float(np.quantile(radii[mask], 0.99)))
    return {
        "cutoffs": cutoffs.tolist(), "groups": groups,
        "example_indices": example_indices, "position_radii": position_radii,
    }


def draw_initialization(pocket, prior, train, seed, args):
    bin_id = np.searchsorted(prior["cutoffs"], pocket.protein_element.numel(), side="right")
    sizes = prior["groups"][bin_id]
    choices = np.random.default_rng(seed).integers(len(sizes), size=args.samples)
    counts = np.asarray(sizes)[choices]
    radius = prior["position_radii"][bin_id] if "position_radii" in prior else None
    if args.initialization == "gaussian":
        return counts, None, radius
    indices = np.asarray(prior["example_indices"][bin_id])[choices]
    return counts, [train[int(index)] for index in indices], radius


def load_model(checkpoint, device):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = EasyDict(state["config"])
    model = get_model(config.model).to(device)
    model.load_state_dict(state["model"])
    return model.eval(), config, state["step"]


def initial_state(size, atom_types, alpha, template, joint_vp):
    features = torch.randn(size, atom_types)
    positions = torch.randn(size, 3)
    if template is not None:
        vocabulary = FeaturizeLigandAtom(pocket=True).atomic_numbers
        one_hot = (template.ligand_element[:, None] == vocabulary).float()
        rotation, triangular = torch.linalg.qr(torch.randn(3, 3))
        rotation *= triangular.diag().sign()
        if torch.linalg.det(rotation) < 0:
            rotation[:, 0] *= -1
        center = template.ligand_pos.mean(dim=0)
        clean_position = (template.ligand_pos - center) @ rotation
        if joint_vp:
            positions = math.sqrt(alpha) * clean_position + math.sqrt(1 - alpha) * positions
        else:
            positions = clean_position + math.sqrt((1 - alpha) / alpha) * positions
        features = math.sqrt(alpha) * one_hot + math.sqrt(1 - alpha) * features
    return features, positions


@torch.inference_mode()
def sample_pocket(model, pocket, counts, seed, args, templates=None, position_radius=None):
    seed_all(seed)
    device = torch.device(args.device)
    featurizer = FeaturizeProteinAtom(pocket=True)
    pocket = featurizer(pocket)
    positions = []
    categories = []
    atom_types = model.atom_out_dim
    alpha = model.alphas[-1].item()
    empty_edges = torch.empty((2, 0), dtype=torch.long)
    empty_bonds = torch.empty(0, dtype=torch.long)
    for start in range(0, len(counts), args.batch_size):
        graph_sizes = counts[start:start + args.batch_size].tolist()
        examples = []
        for offset, size in enumerate(graph_sizes):
            template = None if templates is None else templates[start + offset]
            features, positions_init = initial_state(size, atom_types, alpha, template, model.joint_vp)
            examples.append(ProteinLigandData(
                ligand_atom_feature=features,
                ligand_pos=positions_init,
                protein_atom_feature=pocket.protein_atom_feature,
                protein_atom_feature_full=pocket.protein_atom_feature_full,
                protein_pos=pocket.protein_pos,
                protein_is_backbone=pocket.protein_is_backbone,
            ))
        batch = Batch.from_data_list(examples, follow_batch=FOLLOW_BATCH).to(device)
        try:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=args.bf16):
                coords, _, logits, _ = model.langevin_dynamics_sample(
                    ligand_atom_type=batch.ligand_atom_feature,
                    ligand_pos_init=batch.ligand_pos,
                    ligand_bond_index=empty_edges.to(device),
                    ligand_bond_type=empty_bonds.to(device),
                    ligand_num_node=torch.tensor(graph_sizes, device=device),
                    ligand_batch=batch.ligand_atom_feature_batch,
                    protein_atom_type=batch.protein_atom_feature.float(),
                    protein_atom_feature_full=batch.protein_atom_feature_full.float(),
                    protein_pos=batch.protein_pos,
                    protein_backbone_mask=batch.protein_is_backbone,
                    protein_batch=batch.protein_atom_feature_full_batch,
                    num_graphs=batch.num_graphs,
                    context=None,
                    extend_order=False,
                    extend_radius=False,
                    n_steps=args.steps,
                    step_lr=1e-6 * model.num_timesteps / args.steps,
                    sampling_type=args.method,
                    atom_update=args.atom_update,
                    position_radius=position_radius,
                    eta=args.eta,
                    w_global_pos=1.0,
                    w_local_pos=1.0,
                    w_global_node=1.0,
                    w_local_node=1.0,
                    save_traj=False,
                    progress=False,
                )
            types = logits[:, :len(CROSSDOCKED_ELEMENTS)]
            element = types.argmax(dim=-1).to(torch.int8)
            element[~torch.isfinite(types).all(dim=-1)] = -1
            positions.append(coords.float().cpu().numpy())
            categories.append(element.cpu().numpy())
        except FloatingPointError:
            positions.append(np.full((sum(graph_sizes), 3), np.nan, dtype=np.float32))
            categories.append(np.full(sum(graph_sizes), -1, dtype=np.int8))
    return np.concatenate(positions), np.concatenate(categories)


def save_samples(path, counts, positions, categories, templates=None):
    staging = path.with_suffix(".tmp")
    data = {"counts": counts, "positions": positions, "categories": categories}
    if templates is not None:
        data["initialization_train_ligands"] = np.asarray([item.ligand_filename for item in templates])
    with staging.open("wb") as stream:
        np.savez_compressed(stream, **data)
    staging.replace(path)


def add_sampling_args(parser, default_samples):
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=default_samples)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--method", choices=("generalized", "ddpm_noisy", "ld"), default="generalized")
    parser.add_argument("--atom-update", choices=("ddim", "legacy"),
                        help="Atom-feature update for generalized sampling. Defaults to the checkpoint's process.")
    parser.add_argument("--initialization", choices=("gaussian", "training-terminal"), default="gaussian",
                        help="Initial noise or the forward-diffused terminal distribution of training ligands")
    parser.add_argument("--eta", type=float, default=1.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_sampling_args(parser, default_samples=50)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--split", type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int)
    args = parser.parse_args()
    if min(args.samples, args.batch_size) <= 0 or not 0 <= args.eta <= 1:
        parser.error("Samples and batch size must be positive and eta must be between zero and one")

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    model, config, checkpoint_step = load_model(args.checkpoint, args.device)
    args.atom_update = args.atom_update or ("ddim" if model.joint_vp else "legacy")
    args.steps = model.num_timesteps if args.steps is None else args.steps
    if not 1 <= args.steps <= model.num_timesteps:
        parser.error(f"Sampling steps must be between 1 and {model.num_timesteps}")
    args.seed = config.train.seed if args.seed is None else args.seed
    if args.data_root:
        config.dataset.path = str(args.data_root.resolve())
    if args.split:
        config.dataset.split = str(args.split.resolve())
    _, subsets = get_dataset(config.dataset)
    test = subsets["test"]
    published_test = torch.load(config.dataset.split, map_location="cpu", weights_only=True)["test"]
    if len(test) != len(published_test):
        raise ValueError(f"{len(published_test) - len(test)} test pockets are missing from the dataset")
    stop = len(test) if args.stop is None else args.stop
    if not 0 <= args.start < stop <= len(test):
        parser.error(f"Select a nonempty pocket range within 0 to {len(test)}")
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "manifest.json"
    settings = {
        "checkpoint_sha256": sha256(args.checkpoint), "checkpoint_step": checkpoint_step,
        "split_sha256": sha256(config.dataset.split), "seed": args.seed, "test_pockets": len(test),
        "samples_per_pocket": args.samples, "steps": args.steps, "method": args.method,
        "eta": args.eta, "bf16": args.bf16, "batch_size": args.batch_size, "atom_update": args.atom_update,
        "atom_numbers": list(CROSSDOCKED_ELEMENTS), "initialization": args.initialization,
        "bounded_clean_state": model.joint_vp,
    }
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["settings"] != settings:
            raise ValueError("Sampling settings differ from the existing run. Select another output directory.")
    else:
        manifest = {"settings": settings, "size_prior": fit_size_prior(subsets["train"], args.seed)}
        staging = manifest_path.with_suffix(".tmp")
        staging.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staging.replace(manifest_path)

    prior = manifest["size_prior"]
    for index in range(args.start, stop):
        path = args.output / f"{index:03d}.npz"
        if path.exists():
            continue
        started = time.monotonic()
        pocket = test[index]
        seed = args.seed + index
        counts, templates, radius = draw_initialization(pocket, prior, subsets["train"], seed, args)
        positions, categories = sample_pocket(model, pocket, counts, seed, args, templates, radius)
        save_samples(path, counts, positions, categories, templates)
        print(f"Pocket {index + 1}/{len(test)}: {args.samples} attempts in {time.monotonic() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
