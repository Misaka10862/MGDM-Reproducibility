"""Redock previously evaluated molecules in batches with Uni-Dock's Vina scoring."""

import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
import time

from rdkit import Chem
import torch

from reproduction.cases import CASES, rank_case, shortlist_case
from reproduction.docking import grid_box, ligand_pdbqt, receptor_pdbqt
from reproduction.evaluate import pocket_bootstrap, read_molecule, stats, write_json
from reproduction.sample import sha256


CPU_FALLBACK = {"engine": "autodock-vina", "exhaustiveness": 4, "cpus": 2, "timeout_seconds": 90}


def batch_dock(binary, protein, reference, ligands, output, seed, search, cpu_fallback=False):
    output.mkdir(parents=True, exist_ok=True)
    receptor = output / "receptor.pdbqt"
    receptor_pdbqt(protein, receptor)
    ligand_dir = output / "ligands"
    ligand_dir.mkdir(exist_ok=True)
    indexed = [("reference", reference), *[(f"docked-{i:03d}", mol) for i, mol in ligands]]
    prepared = {}
    errors = {}
    for label, mol in indexed:
        path = ligand_dir / f"{label}.pdbqt"
        try:
            path.write_text(ligand_pdbqt(mol), encoding="utf-8")
            prepared[label] = str(path.resolve())
        except (ValueError, RuntimeError) as error:
            errors[label] = str(error)
    if not prepared:
        return {}, errors, {}

    index_file = output / "ligands.txt"
    index_file.write_text("\n".join(prepared.values()) + "\n", encoding="utf-8")
    center, size = grid_box(reference)
    cmd = [
        str(binary.resolve()), "--receptor", str(receptor.resolve()),
        "--ligand_index", str(index_file.resolve()), "--dir", str(output.resolve()),
        "--scoring", "vina", "--search_mode", search, "--num_modes", "1",
        "--seed", str(seed), "--cpu", "2",
    ]
    for axis, location, width in zip("xyz", center, size):
        cmd.extend([f"--center_{axis}", f"{location:.4f}", f"--size_{axis}", f"{width:.4f}"])
    with (output / "unidock.log").open("w", encoding="utf-8") as log:
        try:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=600)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            if not cpu_fallback:
                raise
            log.write(f"Uni-Dock ended early: {error}\n")

    scores, engines = {}, {}
    for label in prepared:
        pose = output / f"{label}_out.pdbqt"
        if not pose.exists():
            errors[label] = "Uni-Dock returned no pose"
            continue
        energy = next((line for line in pose.read_text().splitlines() if line.startswith("REMARK VINA RESULT:")), None)
        if energy is None:
            errors[label] = "Uni-Dock pose has no Vina score"
            continue
        value = float(energy.split()[3])
        if not math.isfinite(value):
            errors[label] = "Uni-Dock score is nonfinite"
            continue
        scores[label] = value
        engines[label] = "unidock"
        pose.replace(output / f"{label}.pdbqt")
    if cpu_fallback:
        pending = [label for label in prepared if scores.get(label, 0) >= 0]
        for label in pending:
            fallback = [
                sys.executable, "-m", "reproduction.docking", "--receptor", str(receptor),
                "--ligand", prepared[label], "--center", *[f"{x:.4f}" for x in center],
                "--size", *[f"{x:.4f}" for x in size], "--seed", str(seed),
                "--exhaustiveness", str(CPU_FALLBACK["exhaustiveness"]), "--cpus", str(CPU_FALLBACK["cpus"]),
            ]
            try:
                pose = subprocess.check_output(fallback, text=True, stderr=subprocess.PIPE,
                                               timeout=CPU_FALLBACK["timeout_seconds"])
                energy = next(line for line in pose.splitlines() if line.startswith("REMARK VINA RESULT:"))
                value = float(energy.split()[3])
                if math.isfinite(value) and value < scores.get(label, float("inf")):
                    first_line = pose.find("MODEL")
                    (output / f"{label}.pdbqt").write_text(pose[first_line:] if first_line >= 0 else pose,
                                                            encoding="utf-8")
                    scores[label] = value
                    engines[label] = "autodock-vina-cpu"
                    errors.pop(label, None)
            except (subprocess.SubprocessError, ValueError, StopIteration) as error:
                reason = f"CPU fallback for {label}: {type(error).__name__}"
                with (output / "unidock.log").open("a", encoding="utf-8") as log:
                    log.write(reason + "\n")
                if label not in scores:
                    errors[label] = reason
    return scores, errors, engines


def redock_pocket(args, index, protein, ligand, seed):
    source = args.source / f"{index:03d}"
    output = args.output / f"{index:03d}"
    target = output / "metrics.json"
    if target.exists():
        return json.loads(target.read_text(encoding="utf-8"))
    record = json.loads((source / "metrics.json").read_text(encoding="utf-8"))
    reference = read_molecule(ligand)
    raw = source / "generated.sdf"
    poses = []
    if raw.stat().st_size:
        for molecule in Chem.SDMolSupplier(str(raw)):
            if molecule is not None:
                poses.append((int(molecule.GetProp("sample")), molecule))
    started = time.monotonic()
    scores, errors, engines = batch_dock(
        args.binary, protein, reference, poses, output, seed + index, args.search, args.cpu_fallback,
    )
    for label, row in [("reference", record["reference"]), *[(f"docked-{r['sample']:03d}", r) for r in record["rows"]]]:
        if "vina" in row:
            row["input_vina"] = row.pop("vina")
        if label in scores:
            row["vina"] = scores[label]
            if args.cpu_fallback:
                row["vina_engine"] = engines[label]
        elif label in errors:
            row["docking_error"] = errors[label]
    write_json(target, record)
    print(f"Pocket {index + 1}: {len(scores) - ('reference' in scores)}/{len(poses)} docked in {time.monotonic() - started:.2f}s", flush=True)
    return record


def write_rows(path, rows):
    staging = path.with_suffix(".tmp")
    with staging.open("w", newline="", encoding="utf-8") as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=sorted({key for row in rows for key in row}))
            writer.writeheader()
            writer.writerows(rows)
    staging.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--search", choices=("fast", "balance", "detail"), default="fast")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--split", type=Path)
    parser.add_argument("--structures", type=Path)
    parser.add_argument("--cpu-fallback", action="store_true",
                        help="Retry missing or nonnegative GPU scores with CPU AutoDock Vina")
    parser.add_argument("--case-docking-fraction", type=float,
                        help="Composite-rank the indicated strongest fraction of docked case candidates")
    parser.add_argument("--case-qed-min", type=float, default=0.0)
    parser.add_argument("--case-sa-min", type=float, default=0.0)
    args = parser.parse_args()
    if args.case_docking_fraction is not None and (
        not args.structures or not 0 < args.case_docking_fraction <= 1
    ):
        parser.error("Case docking fraction requires --structures and a value in (0, 1]")
    if not (0 <= args.case_qed_min <= 1 and 0 <= args.case_sa_min <= 1):
        parser.error("Case QED and SA minima must be in [0, 1]")
    if (args.case_qed_min or args.case_sa_min) and args.case_docking_fraction is None:
        parser.error("Case QED and SA minima require a case docking fraction")
    if args.structures:
        parameters = json.loads((args.source / "manifest.json").read_text(encoding="utf-8"))["settings"]
        records = [
            (pdb, args.structures / f"{pdb}-pocket.pdb", args.structures / "raw" / f"{pdb}-{component}.sdf")
            for pdb, _, component, _ in CASES
        ]
    else:
        if args.data_root is None or args.split is None:
            parser.error("Provide --data-root and --split for the benchmark, or --structures for the four cases")
        parameters = json.loads((args.source / "evaluation.json").read_text(encoding="utf-8"))
        if sha256(args.split) != parameters["split_sha256"]:
            raise ValueError("The source evaluation and split do not match")
        pairs = torch.load(args.split, map_location="cpu", weights_only=True)["test"]
        records = [(None, args.data_root / p, args.data_root / l) for p, l in pairs]
    environment = {
        "source": str(args.source.resolve()), "source_parameters": parameters,
        "engine": subprocess.check_output([str(args.binary.resolve()), "--version"], text=True).strip(),
        "binary_sha256": sha256(args.binary), "search_mode": args.search, "score": "vina",
    }
    if args.case_docking_fraction is not None:
        environment["case_docking_fraction"] = args.case_docking_fraction
    if args.case_qed_min or args.case_sa_min:
        environment["case_property_minima"] = {"qed": args.case_qed_min, "sa": args.case_sa_min}
    if args.cpu_fallback:
        environment["cpu_fallback"] = CPU_FALLBACK
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        ranking_keys = {"case_docking_fraction", "case_property_minima"} if args.structures else set()
        if {key: value for key, value in previous.items() if key not in ranking_keys} != {
            key: value for key, value in environment.items() if key not in ranking_keys
        }:
            raise ValueError("Existing results come from a different input or docking configuration")
    write_json(manifest_path, environment)

    pockets = []
    for index, (pdb, protein, ligand) in enumerate(records):
        pocket = redock_pocket(args, index, protein, ligand, parameters["seed"])
        pockets.append(pocket)
        if pdb:
            ranked = rank_case(pocket["rows"])
            if args.case_docking_fraction is not None:
                write_rows(args.output / f"{pdb}-all-ranked.csv", ranked)
                ranked = rank_case(shortlist_case(
                    pocket["rows"], args.case_docking_fraction, args.case_qed_min, args.case_sa_min,
                ))
            write_rows(args.output / f"{pdb}-ranking.csv", ranked)
    if not args.structures:
        summary = json.loads((args.source / "summary.json").read_text(encoding="utf-8"))
        rows = [row for pocket in pockets for row in pocket["rows"]]
        summary["docking"] = environment
        summary["property_stats"]["vina"] = stats(rows, "vina")
        summary["generated"]["vina"] = summary["property_stats"]["vina"]["mean"]
        summary["reference"]["vina"] = stats([item["reference"] for item in pockets], "vina")
        summary["delta_vs_paper"].pop("vina", None)
        if summary["generated"]["vina"] is not None:
            summary["delta_vs_paper"]["vina"] = summary["generated"]["vina"] - summary["paper_mgdm"]["vina"]
        summary["pocket_bootstrap_95pct"] = pocket_bootstrap(pockets, parameters["seed"])
        write_rows(args.output / "molecules.csv", rows)
        write_json(args.output / "summary.json", summary)
        print(summary["property_stats"]["vina"])


if __name__ == "__main__":
    main()
