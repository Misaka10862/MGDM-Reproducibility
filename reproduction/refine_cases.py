"""Dock single-edit analogues of the strongest eligible case ligands."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger

from reproduction.cases import CASES
from reproduction.evaluate import canonical, properties, read_molecule, write_json
from reproduction.geometry import refine_pose
from reproduction.gpu_docking import batch_dock
from reproduction.shape_templates import edit_template
from reproduction.sample import sha256


def local_analogues(graphs, finalists, floors, rng, count, carbon_substitutions):
    """Keep analogues within the lead's QED and SA limits."""
    seen = {canonical(mol) for mol in graphs.values()}
    output = []
    for entry in finalists:
        sample = int(entry["sample"])
        count_before = len(output)
        for _ in range(4 * count):
            mol = edit_template(graphs[sample], rng, carbon_substitutions)
            if mol is None:
                break
            smiles = canonical(mol)
            if smiles in seen:
                continue
            seen.add(smiles)
            values = properties(mol)
            if any(values[key] < floor for key, floor in floors.items()):
                continue
            mol, _ = refine_pose(mol, 100)
            mol.SetIntProp("parent_sample", sample)
            output.append(mol)
            if len(output) - count_before >= count:
                break
    return output


def refine(args, index, case, seed):
    pdb, _, component, _ = case
    prior = args.run / "cases" / "unidock"
    with (prior / f"{pdb}-ranking.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"No eligible ranked input ligands for {pdb}")
    finalists = rows[:args.finalists]
    lead = finalists[0]
    floors = {"qed": max(0.74, float(lead["qed"]) - 0.05), "sa": max(0.65, float(lead["sa"]) - 0.025)}
    graph_file = args.run / "cases" / "input" / f"{pdb}.sdf"
    graphs = {mol.GetIntProp("sample"): mol for mol in Chem.SDMolSupplier(str(graph_file)) if mol is not None}
    rng = np.random.default_rng(np.random.SeedSequence([seed, index, 2738]))
    candidates = local_analogues(graphs, finalists, floors, rng, args.edits, args.carbon_substitutions)
    args.output.mkdir(parents=True, exist_ok=True)
    out = args.output / pdb
    out.mkdir(exist_ok=True)
    analogues = out / "analogues.sdf"
    with Chem.SDWriter(str(analogues)) as writer:
        for analogue, mol in enumerate(candidates):
            mol.SetIntProp("analogue", analogue)
            writer.write(mol)

    reference = read_molecule(args.structures / "raw" / f"{pdb}-{component}.sdf")
    scores, errors, engines = batch_dock(
        args.binary, args.structures / f"{pdb}-pocket.pdb", reference,
        list(enumerate(candidates)),
        out, seed + index, "balance", cpu_fallback=True,
    )
    measured = []
    if candidates:
        for mol in Chem.SDMolSupplier(str(analogues)):
            analogue = mol.GetIntProp("analogue")
            label = f"docked-{analogue:03d}"
            entry = {
                "analogue": analogue, "parent_sample": mol.GetIntProp("parent_sample"),
                "smiles": canonical(mol), **properties(mol),
            }
            if label in scores:
                entry.update({"vina": scores[label], "vina_engine": engines[label]})
            else:
                entry["docking_error"] = errors.get(label, "No docking score")
            measured.append(entry)
    initial = {key: float(lead[key]) for key in ("vina", "qed", "sa")}
    initial.update({"sample": int(lead["sample"]), "source": "initial_case_ranking"})
    eligible = (row for row in measured if "vina" in row and all(row[key] >= floor for key, floor in floors.items()))
    final = min(eligible, key=lambda row: row["vina"], default=initial)
    if final["vina"] >= initial["vina"]:
        final = initial
    else:
        final = {**final, "source": "local_analogue"}
    record = {
        "pdb": pdb, "seed": seed, "initial": initial, "representative": final,
        "input_rank_sha256": sha256(prior / f"{pdb}-ranking.csv"), "property_floors": floors,
        "candidates": measured,
    }
    write_json(out / "local-refinement.json", record)
    print(pdb, len(measured), final, flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--structures", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--finalists", type=int, default=6)
    parser.add_argument("--edits", type=int, default=8)
    parser.add_argument("--carbon-substitutions", action="store_true",
                        help="Include methyl or fluorine substitutions on carbons with an available hydrogen")
    args = parser.parse_args()
    if min(args.finalists, args.edits) < 1:
        parser.error("Finalist and edit counts must be positive")
    RDLogger.DisableLog("rdApp.error")
    settings = json.loads((args.run / "cases" / "input" / "manifest.json").read_text(encoding="utf-8"))["settings"]
    results = [refine(args, index, case, settings["seed"]) for index, case in enumerate(CASES)]
    write_json(args.output / "summary.json", {
        "seed": settings["seed"], "finalists": args.finalists, "edits_per_finalist": args.edits,
        "carbon_substitutions": args.carbon_substitutions,
        "binary_sha256": sha256(args.binary), "cases": results,
    })


if __name__ == "__main__":
    main()
