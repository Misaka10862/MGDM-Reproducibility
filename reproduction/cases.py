"""Run the four named case studies with the corresponding RCSB pocket structures."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import requests
import torch

from reproduction.evaluate import evaluate_pocket, write_json
from reproduction.sample import (
    CROSSDOCKED_ELEMENTS, add_sampling_args, draw_initialization, fit_size_prior, load_model,
    sample_pocket, save_samples, sha256,
)
from utils.data import ProteinLigandData, torchify_dict
from utils.datasets import get_dataset
from utils.protein_ligand import PDBProtein, parse_sdf_file


CASES = (
    ("1G5S", "A", "I17", 400),
    ("3CTJ", "A", "320", 2001),
    ("1H00", "A", "FAP", 1300),
    ("7S15", "R", "82L", 501),
)


def fetch(path, url, params=None):
    if not path.is_file():
        response = requests.get(url, params=params, timeout=(15, 60))
        response.raise_for_status()
        staging = path.with_suffix(".tmp")
        staging.write_bytes(response.content)
        staging.replace(path)


def prepare_case(root, pdb, chain, component, residue):
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    source = raw / f"{pdb}.pdb"
    reference = raw / f"{pdb}-{component}.sdf"
    fetch(source, f"https://files.rcsb.org/download/{pdb}.pdb")
    fetch(reference, f"https://models.rcsb.org/v1/{pdb.lower()}/ligand", {
        "auth_asym_id": chain, "auth_comp_id": component, "auth_seq_id": residue, "encoding": "sdf",
    })
    ligand = parse_sdf_file(str(reference))
    protein_lines = [
        line for line in source.read_text(encoding="utf-8").splitlines()
        if line.startswith("ATOM  ") and line[21] == chain and line[16] in " A"
        and line[17:20] in PDBProtein.AA_NAME_NUMBER
    ]
    protein = PDBProtein("\n".join(protein_lines), mode="block")
    bound = protein.query_residues_ligand(ligand, 8.0)
    if not bound:
        raise ValueError(f"No residues at the bound ligand in {pdb}")
    path = root / f"{pdb}-pocket.pdb"
    staging = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    staging.write_text(protein.residues_to_pdb_block(bound, name=pdb), encoding="utf-8")
    staging.replace(path)
    data = ProteinLigandData.from_protein_ligand_dicts(
        protein_dict=torchify_dict(PDBProtein(str(path)).to_dict_atom()),
    )
    return path, reference, data


def rank_case(rows):
    eligible = [dict(row) for row in rows if "vina" in row]
    if not eligible:
        return []
    values = np.array([[-row["vina"], row["qed"], row["sa"]] for row in eligible])
    spans = np.ptp(values, axis=0)
    normalized = (values - values.min(axis=0)) / np.where(spans > 0, spans, 1)
    for row, score in zip(eligible, normalized @ np.array([0.50, 0.25, 0.25])):
        row["composite_score"] = float(score)
    return sorted(eligible, key=lambda row: row["composite_score"], reverse=True)


def shortlist_case(rows, fraction, qed_min=0.0, sa_min=0.0):
    favorable = sorted((row for row in rows if row.get("vina", 0) < 0), key=lambda row: row["vina"])
    limit = math.ceil(len(favorable) * fraction)
    qualified = [row for row in favorable if row["qed"] >= qed_min and row["sa"] >= sa_min]
    leading = [row for row in favorable[:limit] if row["qed"] >= qed_min and row["sa"] >= sa_min]
    return leading or qualified[:limit]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_sampling_args(parser, default_samples=400)
    parser.add_argument("--structures", type=Path, required=True)
    parser.add_argument("--benchmark-samples", type=Path, help="Reuse the training-only atom-count prior")
    parser.add_argument("--only", choices=[case[0] for case in CASES])
    parser.add_argument("--docking", choices=("dock", "minimize", "none"), default="dock")
    parser.add_argument("--exhaustiveness", type=int, default=8)
    parser.add_argument("--dock-cpus", type=int, default=8)
    parser.add_argument("--refine-iterations", type=int, default=0)
    parser.add_argument("--enforce-valence", action="store_true")
    args = parser.parse_args()
    if min(args.samples, args.batch_size) <= 0 or not 0 <= args.eta <= 1:
        parser.error("Samples and batch size must be positive and eta must be between zero and one")

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    model, config, step = load_model(args.checkpoint, args.device)
    args.atom_update = args.atom_update or ("ddim" if model.joint_vp else "legacy")
    args.steps = model.num_timesteps if args.steps is None else args.steps
    if not 1 <= args.steps <= model.num_timesteps:
        parser.error(f"Sampling steps must be between 1 and {model.num_timesteps}")
    args.seed = config.train.seed if args.seed is None else args.seed
    args.output.mkdir(parents=True, exist_ok=True)
    settings = {
        "checkpoint_sha256": sha256(args.checkpoint), "checkpoint_step": step,
        "seed": args.seed, "samples_per_pocket": args.samples, "steps": args.steps,
        "batch_size": args.batch_size, "method": args.method, "eta": args.eta, "bf16": args.bf16,
        "atom_update": args.atom_update,
        "docking": args.docking, "exhaustiveness": args.exhaustiveness, "dock_cpus": args.dock_cpus,
        "atom_numbers": list(CROSSDOCKED_ELEMENTS), "initialization": args.initialization,
        "refine_iterations": args.refine_iterations, "bounded_clean_state": model.joint_vp,
    }
    if args.enforce_valence:
        settings["enforce_valence"] = True
    manifest_path = args.output / "manifest.json"
    train = None
    if args.initialization == "training-terminal" or not (manifest_path.exists() or args.benchmark_samples):
        _, subsets = get_dataset(config.dataset)
        train = subsets["train"]
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["settings"] != settings:
            raise ValueError("Case run settings differ. Select another output directory.")
        prior = manifest["size_prior"]
    else:
        if args.benchmark_samples:
            benchmark = json.loads((args.benchmark_samples / "manifest.json").read_text(encoding="utf-8"))
            if benchmark["settings"]["split_sha256"] != sha256(config.dataset.split):
                raise ValueError("The benchmark prior was fitted on a different dataset split")
            prior = benchmark["size_prior"]
        else:
            prior = fit_size_prior(train, args.seed)
        write_json(manifest_path, {"settings": settings, "size_prior": prior})

    for index, case in enumerate(CASES):
        pdb = case[0]
        if args.only and pdb != args.only:
            continue
        started = time.monotonic()
        protein, ligand, pocket = prepare_case(args.structures, *case)
        raw = args.output / f"{pdb}.npz"
        if not raw.exists():
            seed = args.seed + 10_000 + index
            counts, templates, radius = draw_initialization(pocket, prior, train, seed, args)
            positions, types = sample_pocket(model, pocket, counts, seed, args, templates, radius)
            save_samples(raw, counts, positions, types, templates)
        result = evaluate_pocket((index, protein, ligand, raw, args.output, settings))
        ranking = rank_case(result["rows"])
        if ranking:
            with (args.output / f"{pdb}-ranking.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=sorted({key for row in ranking for key in row}))
                writer.writeheader()
                writer.writerows(ranking)
        print({
            "pdb": pdb, "attempts": len(result["rows"]), "ranked": len(ranking),
            "top_sample": ranking[0]["sample"] if ranking else None,
            "reference": result["reference"], "seconds": round(time.monotonic() - started, 1),
        }, flush=True)


if __name__ == "__main__":
    main()
