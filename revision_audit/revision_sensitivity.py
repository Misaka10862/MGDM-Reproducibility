"""Matched-seed MGDM inference sensitivity, with model weights frozen."""
from contextlib import contextmanager
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from rdkit import Chem, RDLogger
from scipy.spatial.distance import cdist
import torch

from models.epsnet import mgdm_adapter
from reproduction.evaluate import reconstruct, properties
from reproduction.sample import CROSSDOCKED_ELEMENTS, draw_initialization, load_model, sample_pocket, save_samples
from utils.datasets import get_dataset

BASE = Path("results/baseline-benchmark/samples")
OUT = Path("results/revision-audit/condition-sensitivity")
CKPT = Path("results/train-resumed/best.pt")
POCKETS = tuple(range(0, 100, 5))
MODES = ("full", "cross_attention_off", "pocket_signal_off")


def zero_output(_module, _input, output):
    return torch.zeros_like(output)


@contextmanager
def intervention(model, mode):
    hooks = []
    get_edges = mgdm_adapter.get_edges
    if mode != "full":
        hooks += [model.atten_layer.attn2.register_forward_hook(zero_output),
                  model.atten_layer.attn2p.register_forward_hook(zero_output)]
    if mode == "pocket_signal_off":
        hooks.append(model.protein_encoder.register_forward_hook(zero_output))

        def remove_cross_edges(x, batch, ligand_batch, protein_cutoff, ligand_cutoff, ligand_edge=None):
            edges = get_edges(x, batch, ligand_batch, protein_cutoff, ligand_cutoff, ligand_edge)
            is_ligand = edges < ligand_batch.numel()
            return edges[:, is_ligand[0] == is_ligand[1]]

        mgdm_adapter.get_edges = remove_cross_edges
    try:
        yield
    finally:
        for hook in hooks:
            hook.remove()
        mgdm_adapter.get_edges = get_edges


def main():
    RDLogger.DisableLog("rdApp.*")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    model, config, step = load_model(CKPT, "cuda")
    config.dataset.path = str(Path("data/crossdocked_pocket10").resolve())
    config.dataset.split = str(Path("data/pocket2mol_split.pt").resolve())
    _, subsets = get_dataset(config.dataset)
    prior = json.loads((BASE / "manifest.json").read_text())["size_prior"]
    args = SimpleNamespace(samples=10, device="cuda", batch_size=10, bf16=True, steps=250, method="generalized",
                           atom_update="legacy", eta=1.0, initialization="gaussian")
    rows = []
    for index in POCKETS:
        data = subsets["test"][index]
        seed = 2024 + index
        counts, _, radius = draw_initialization(data, prior, subsets["train"], seed, args)
        with np.load(BASE / f"{index:03d}.npz", allow_pickle=False) as stored:
            assert (counts == stored["counts"][:args.samples]).all()
        for mode in MODES:
            folder = OUT / mode
            folder.mkdir(exist_ok=True, parents=True)
            path = folder / f"{index:03d}.npz"
            if not path.exists():
                with intervention(model, mode):
                    coords, types = sample_pocket(model, data, counts, seed, args, position_radius=radius)
                save_samples(path, counts, coords, types)
            else:
                with np.load(path, allow_pickle=False) as stored:
                    assert np.array_equal(counts, stored["counts"])
                    coords, types = stored["positions"], stored["categories"]
            offset = 0
            for sample, count in enumerate(counts):
                stop = offset + int(count)
                mol, error = reconstruct(coords[offset:stop], types[offset:stop], CROSSDOCKED_ELEMENTS)
                offset = stop
                row = dict(mode=mode, pocket=index, sample=sample, valid=mol is not None, error=error,
                           connected=mol is not None and len(Chem.GetMolFrags(mol)) == 1)
                if row["connected"]:
                    distance = cdist(mol.GetConformer().GetPositions(), data.protein_pos.numpy())
                    min_distances = distance.min(axis=1)
                    row.update(qed=properties(mol)["qed"], near_fraction=float(np.mean(min_distances <= 4)),
                               severe_close_fraction=float(np.mean(min_distances < 1.0)))
                rows.append(row)
        print(f"pocket {index:03d} complete", flush=True)
    summary = dict(checkpoint_step=step, pockets=POCKETS, attempts_per_pocket=args.samples, modes={})
    for mode in MODES:
        batch = [row for row in rows if row["mode"] == mode]
        summary["modes"][mode] = dict(attempts=len(batch), valid=sum(row["valid"] for row in batch),
            connected=sum(row["connected"] for row in batch),
            **{key: float(np.mean([row[key] for row in batch if key in row]))
               if any(key in row for row in batch) else None
               for key in ("qed", "near_fraction", "severe_close_fraction")})
    with (OUT / "rows.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted(set().union(*rows)))
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "summary.json").write_text(json.dumps(summary, allow_nan=False, indent=2)+"\n")


if __name__ == "__main__":
    main()
