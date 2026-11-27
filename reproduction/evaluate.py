"""Evaluate raw sampling attempts against the fixed CrossDocked test set."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import os
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Crippen, QED, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Contrib.SA_Score import sascorer
import torch

from reproduction.geometry import (
    combine_geometry, compare_geometry, count_geometry, embed_pose, empty_geometry, refine_pose, relaxation_rmsd,
    serialize_geometry,
)
from reproduction.sample import sha256
from utils.protein_ligand import ATOM_FAMILIES
from utils.reconstruct import MolReconsError, reconstruct_from_generated


PAPER_MGDM = {
    "validity": 0.827, "novelty": 1.000, "uniqueness": 0.989, "sim_ref": 0.119,
    "vina": -6.797, "qed": 0.614, "sa": 0.626, "logp": 1.781, "tpsa": 96.428,
    "js_cc": 0.0136, "js_pairs": 0.0055, "mean_rings": 3.06, "median_mmff_rmsd": 1.10,
}
FINGERPRINT = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def read_molecule(path):
    mol = Chem.SDMolSupplier(str(path), removeHs=True, sanitize=True)[0]
    if mol is None:
        raise ValueError(f"RDKit could not read {path}")
    return mol


def canonical(mol):
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)


def training_smiles(path):
    try:
        return canonical(read_molecule(path))
    except (OSError, ValueError, RuntimeError, IndexError):
        return None


def properties(mol):
    return {
        "qed": float(QED.qed(mol)),
        "sa": (10.0 - sascorer.calculateScore(mol)) / 9.0,
        "logp": float(Crippen.MolLogP(mol)),
        "tpsa": float(rdMolDescriptors.CalcTPSA(mol)),
    }


def write_json(path, data):
    staging = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    staging.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    staging.replace(path)


def reconstruct(positions, categories, atom_numbers, enforce_valence=False):
    if not np.isfinite(positions).all() or np.any(categories < 0):
        return None, "nonfinite"
    if np.any(categories >= len(atom_numbers)):
        return None, "unknown_element"
    elements = np.asarray(atom_numbers)[categories]
    if np.any((elements < 1) | (elements > 118)):
        return None, "unknown_element"
    try:
        mol = reconstruct_from_generated(
            torch.from_numpy(positions),
            torch.from_numpy(elements),
            torch.zeros((len(elements), len(ATOM_FAMILIES)), dtype=torch.bool),
            enforce_valence=enforce_valence,
        )
        Chem.SanitizeMol(mol)
        mol = Chem.RemoveHs(mol)
        if not mol.GetNumHeavyAtoms():
            return None, "empty"
    except (MolReconsError, ValueError, RuntimeError):
        return None, "sanitization"
    return mol, None


def evaluate_pocket(task):
    index, protein_path, ligand_path, sample_path, output, settings = task
    pocket_output = output / f"{index:03d}"
    pocket_output.mkdir(exist_ok=True)
    record = pocket_output / "metrics.json"
    if record.exists():
        return json.loads(record.read_text(encoding="utf-8"))

    with np.load(sample_path, allow_pickle=False) as samples:
        counts, coords, categories = samples["counts"], samples["positions"], samples["categories"]
    if (
        len(counts) != settings["samples_per_pocket"] or np.any(counts < 1)
        or coords.shape != (int(counts.sum()), 3) or categories.shape != (int(counts.sum()),)
    ):
        raise ValueError(f"Unexpected sample dimensions in {sample_path}")
    RDLogger.DisableLog("rdApp.error")
    reference = read_molecule(ligand_path)
    reference_fp = FINGERPRINT.GetFingerprint(reference)
    reference_stats = properties(reference)
    reference_geometry = empty_geometry()
    count_geometry(reference, reference_geometry)
    docking = None
    if settings["docking"] != "none":
        from reproduction.docking import PocketDocking

        try:
            docking = PocketDocking(
                protein_path, reference, pocket_output / "receptor.pdbqt",
                settings["seed"] + index, settings["exhaustiveness"], settings.get("dock_cpus", 1),
            )
            reference_stats["vina"], _ = docking.dock(reference, settings["docking"])
        except (RuntimeError, ValueError, IndexError) as error:
            reference_stats["vina_error"] = str(error)

    generated_geometry = empty_geometry()
    rows = []
    offset = 0
    graphs = None
    if settings.get("molecular_graphs") == "per_pocket_sdf":
        graphs = {}
        graph_path = sample_path.with_suffix(".sdf")
        if graph_path.stat().st_size:
            for molecule in Chem.SDMolSupplier(str(graph_path), removeHs=True, sanitize=True):
                if molecule is not None:
                    sample = molecule.GetIntProp("sample")
                    if not 0 <= sample < len(counts) or sample in graphs or molecule.GetNumAtoms() != counts[sample]:
                        raise ValueError(f"Invalid sample index or atom count in {graph_path}")
                    graphs[sample] = molecule
    writer = Chem.SDWriter(str(pocket_output / "generated.sdf"))
    try:
        for sample, count in enumerate(counts):
            next_offset = offset + int(count)
            if graphs is None:
                mol, error = reconstruct(
                    coords[offset:next_offset], categories[offset:next_offset], settings["atom_numbers"],
                    settings.get("enforce_valence", False),
                )
            else:
                mol = graphs.get(sample)
                error = None if mol is not None else "template_assembly"
            offset = next_offset
            row = {"pocket": index, "sample": sample, "atoms": int(count), "valid": mol is not None}
            rows.append(row)
            if error:
                row["error"] = error
                continue
            row["smiles"] = canonical(mol)
            row["connected"] = len(Chem.GetMolFrags(mol)) == 1
            if not row["connected"]:
                continue
            if settings.get("embed_conformer"):
                try:
                    mol, row["embedding_rmsd"] = embed_pose(mol, settings["seed"] + 1000 * index + sample)
                except (ValueError, RuntimeError) as error:
                    row["embedding_error"] = str(error)
            if settings.get("refine_iterations", 0):
                try:
                    mol, row["refinement_rmsd"] = refine_pose(mol, settings["refine_iterations"])
                except (ValueError, RuntimeError) as error:
                    row["refinement_error"] = str(error)
            row.update(properties(mol))
            row["sim_ref"] = float(DataStructs.TanimotoSimilarity(reference_fp, FINGERPRINT.GetFingerprint(mol)))
            try:
                count_geometry(mol, generated_geometry)
                row["mmff_rmsd"] = relaxation_rmsd(mol)
            except (ValueError, RuntimeError) as error:
                row["geometry_error"] = str(error)
                row["mmff_rmsd"] = None
            if docking is not None:
                try:
                    row["vina"], pose = docking.dock(mol, settings["docking"])
                    if pose:
                        (pocket_output / f"docked-{sample:03d}.pdbqt").write_text(pose, encoding="utf-8")
                except (RuntimeError, ValueError, IndexError) as error:
                    row["docking_error"] = str(error)
            mol.SetIntProp("sample", sample)
            for key in ("qed", "sa", "logp", "tpsa", "sim_ref", "vina"):
                if key in row:
                    mol.SetDoubleProp(key, row[key])
            writer.write(mol)
    finally:
        writer.close()
    result = {
        "pocket": index, "rows": rows, "reference": reference_stats,
        "generated_geometry": serialize_geometry(generated_geometry),
        "reference_geometry": serialize_geometry(reference_geometry),
    }
    write_json(record, result)
    return result


def stats(rows, key):
    values = [row[key] for row in rows if row.get(key) is not None]
    return {
        "n": len(values), "mean": float(np.mean(values)) if values else None,
        "sd": float(np.std(values)) if values else None,
    }


def pocket_bootstrap(pockets, seed):
    if len(pockets) < 2:
        return {}
    draws = np.random.default_rng(seed).integers(len(pockets), size=(1000, len(pockets)))
    counts = np.array([len(pocket["rows"]) for pocket in pockets])
    intervals = {}
    for label, field in (("validity", "valid"), ("connected_validity", "connected")):
        successes = np.array([sum(bool(row.get(field)) for row in pocket["rows"]) for pocket in pockets])
        values = successes[draws].sum(axis=1) / counts[draws].sum(axis=1)
        intervals[label] = np.quantile(values, [0.025, 0.975]).tolist()
    for field in ("vina", "qed", "sa", "logp", "tpsa", "sim_ref"):
        per_pocket = [[row[field] for row in pocket["rows"] if row.get(field) is not None] for pocket in pockets]
        values = np.array([sum(group) for group in per_pocket])[draws].sum(axis=1)
        measured = np.array([len(group) for group in per_pocket])[draws].sum(axis=1)
        if measured.any():
            intervals[field] = np.quantile(values[measured > 0] / measured[measured > 0], [0.025, 0.975]).tolist()
    return intervals


def summarize(pockets, known_smiles):
    rows = [row for pocket in pockets for row in pocket["rows"]]
    valid = [row for row in rows if row["valid"]]
    connected = [row for row in valid if row["connected"]]
    smiles = {row["smiles"] for row in connected}
    references = [pocket["reference"] for pocket in pockets]
    metrics = {
        "validity": len(valid) / len(rows),
        "connected_validity": len(connected) / len(rows),
        "uniqueness": len(smiles) / len(connected) if connected else None,
        "novelty": len(smiles - known_smiles) / len(smiles) if smiles and known_smiles else None,
    }
    generated_stats = {key: stats(connected, key) for key in ("vina", "qed", "sa", "logp", "tpsa", "sim_ref")}
    metrics.update({key: value["mean"] for key, value in generated_stats.items()})
    rmsds = [row["mmff_rmsd"] for row in connected if row["mmff_rmsd"] is not None]
    metrics["median_mmff_rmsd"] = float(np.median(rmsds)) if rmsds else None
    generated, reference = empty_geometry(), empty_geometry()
    for pocket in pockets:
        combine_geometry(generated, pocket["generated_geometry"])
        combine_geometry(reference, pocket["reference_geometry"])
    geometry = compare_geometry(generated, reference)
    metrics.update({key: geometry[key] for key in ("js_cc", "js_pairs", "mean_rings")})
    summary = {
        "pockets": len(pockets), "attempts": len(rows), "valid": len(valid), "connected": len(connected),
        "unique": len(smiles), "known_training_smiles": len(known_smiles), "mmff_evaluated": len(rmsds),
        "generated": metrics, "property_stats": generated_stats,
        "reference": {key: stats(references, key) for key in ("vina", "qed", "sa", "logp", "tpsa")},
        "geometry": geometry,
    }
    return rows, summary, generated, reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--docking", choices=("dock", "score", "minimize", "none"), default="score")
    parser.add_argument("--exhaustiveness", type=int, default=8)
    parser.add_argument("--refine-iterations", type=int, default=0,
                        help="Restrained MMFF refinement of generated poses before geometry and docking evaluation")
    parser.add_argument("--enforce-valence", action="store_true",
                        help="Prune overvalent reconstructed bonds and retain required formal charges")
    parser.add_argument("--embed-conformer", action="store_true",
                        help="Embed an ETKDG conformer for the reconstructed graph and align it to the sampled pose")
    parser.add_argument("--partial", action="store_true", help="Evaluate the present pockets as a labeled pilot")
    args = parser.parse_args()

    manifest = json.loads((args.samples / "manifest.json").read_text(encoding="utf-8"))
    parameters = {
        **manifest["settings"], "docking": args.docking, "exhaustiveness": args.exhaustiveness,
        "refine_iterations": args.refine_iterations,
    }
    if args.enforce_valence:
        parameters["enforce_valence"] = True
    if args.embed_conformer:
        parameters["embed_conformer"] = True
    if sha256(args.split) != parameters["split_sha256"]:
        raise ValueError("The evaluation split does not match the sampling split")
    names = torch.load(args.split, map_location="cpu", weights_only=True)
    selected = [i for i in range(len(names["test"])) if (args.samples / f"{i:03d}.npz").is_file()]
    if not selected or (not args.partial and len(selected) != len(names["test"])):
        raise ValueError(f"Found {len(selected)} of {len(names['test'])} required sample files")
    args.output.mkdir(parents=True, exist_ok=True)
    config_path = args.output / "evaluation.json"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != parameters:
        raise ValueError("Evaluation settings differ from the existing output directory")
    write_json(config_path, parameters)
    tasks = [
        (i, args.data_root / names["test"][i][0], args.data_root / names["test"][i][1],
         args.samples / f"{i:03d}.npz", args.output, parameters)
        for i in selected
    ]
    known_path = args.data_root / f"training_smiles-{parameters['split_sha256'][:12]}.json"
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if known_path.exists():
            known = set(json.loads(known_path.read_text(encoding="utf-8")))
        else:
            paths = sorted({args.data_root / ligand for _, ligand in names["train"]})
            values = list(pool.map(training_smiles, paths, chunksize=128))
            known = {value for value in values if value}
            write_json(known_path, sorted(known))
            print(f"Training novelty reference: {len(paths):,} files, {sum(v is None for v in values):,} unreadable, {len(known):,} unique", flush=True)
        pockets = []
        for pocket in pool.map(evaluate_pocket, tasks, chunksize=1):
            pockets.append(pocket)
            print(f"Evaluated pocket {pocket['pocket'] + 1} ({len(pockets)}/{len(tasks)})", flush=True)

    rows, summary, generated, reference = summarize(pockets, known)
    summary["complete_paper_benchmark"] = len(pockets) == 100 and parameters["samples_per_pocket"] == 50
    summary["pocket_bootstrap_95pct"] = pocket_bootstrap(pockets, parameters["seed"])
    summary["paper_mgdm"] = PAPER_MGDM
    summary["delta_vs_paper"] = {
        key: summary["generated"][key] - value
        for key, value in PAPER_MGDM.items()
        if summary["generated"].get(key) is not None
    }
    write_json(args.output / "summary.json", summary)
    write_json(args.output / "histograms.json", {
        "generated": serialize_geometry(generated), "reference": serialize_geometry(reference),
    })
    with (args.output / "molecules.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted({key for row in rows for key in row}))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary["generated"], indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
