"""Compare the reference and ranked case poses by heavy-atom residue contacts."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import cdist

from reproduction.cases import CASES
from reproduction.evaluate import read_molecule, write_json


def atom_positions(path, pdbqt=False):
    coordinates = []
    residues = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        element = line.split()[-1] if pdbqt else line[76:78].strip()
        if element.upper().startswith("H"):
            continue
        coordinates.append([float(line[offset:offset + 8]) for offset in (30, 38, 46)])
        residues.append(f"{line[21].strip()}:{line[17:20].strip()}{line[22:27].strip()}")
    if not coordinates:
        raise ValueError(f"No heavy atoms in {path}")
    return np.asarray(coordinates), residues


def contacts(protein, residues, ligand, cutoff):
    distances = cdist(protein, ligand).min(axis=1)
    return sorted({residue for residue, distance in zip(residues, distances) if distance <= cutoff})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--structures", type=Path, required=True)
    parser.add_argument("--distance", type=float, default=4.0)
    parser.add_argument("--top", type=int, default=3)
    args = parser.parse_args()
    details = {}
    property_rows = {}
    for index, (pdb, _, component, _) in enumerate(CASES):
        result_dir = args.results / f"{index:03d}"
        record = result_dir / "metrics.json"
        if not record.is_file():
            continue
        result = json.loads(record.read_text(encoding="utf-8"))
        protein, residues = atom_positions(args.structures / f"{pdb}-pocket.pdb")
        ref = read_molecule(args.structures / "raw" / f"{pdb}-{component}.sdf")
        ref_contacts = contacts(protein, residues, ref.GetConformer().GetPositions(), args.distance)
        ranked_path = args.results / f"{pdb}-ranking.csv"
        ranked = []
        if ranked_path.exists():
            with ranked_path.open(encoding="utf-8", newline="") as stream:
                ranked = list(csv.DictReader(stream))
        full_ranking = args.results / f"{pdb}-all-ranked.csv"
        if full_ranking.exists():
            with full_ranking.open(encoding="utf-8", newline="") as stream:
                property_rows[pdb] = list(csv.DictReader(stream))
        else:
            property_rows[pdb] = ranked
        targets = []
        for row in ranked[:args.top]:
            sample = int(row["sample"])
            pose = result_dir / f"docked-{sample:03d}.pdbqt"
            if not pose.exists():
                continue
            ligand, _ = atom_positions(pose, pdbqt=True)
            found = contacts(protein, residues, ligand, args.distance)
            shared = sorted(set(found) & set(ref_contacts))
            targets.append({
                "sample": sample, "vina": float(row["vina"]), "qed": float(row["qed"]),
                "sa": float(row["sa"]), "composite_score": float(row["composite_score"]),
                "contact_residues": found, "shared_reference_contacts": shared,
                "reference_contact_recall": len(shared) / len(ref_contacts) if ref_contacts else None,
            })
        details[pdb] = {
            "attempts": len(result["rows"]), "valid": sum(row["valid"] for row in result["rows"]),
            "connected": sum(bool(row.get("connected")) for row in result["rows"]), "ranked": len(ranked),
            "reference": result["reference"], "reference_contact_residues": ref_contacts,
            "top_poses": targets,
        }
    output = args.results / "case_contacts.json"
    write_json(output, {"distance_angstrom": args.distance, "cases": details})
    print(output)
    scores = [float(row["vina"]) for rows in property_rows.values() for row in rows]
    if scores:
        fig, axes = plt.subplots(2, 2, figsize=(9.5, 7.8), layout="constrained")
        scatter = None
        for ax, (pdb, _, _, _) in zip(axes.flat, CASES):
            rows = property_rows.get(pdb, [])
            if rows:
                scatter = ax.scatter(
                    [float(row["qed"]) for row in rows], [float(row["sa"]) for row in rows],
                    c=[float(row["vina"]) for row in rows], vmin=min(scores), vmax=max(scores),
                    cmap="viridis", s=14, alpha=0.85, linewidths=0,
                )
            ax.set(
                xlabel="QED", ylabel="SA score", xlim=(0, 1), ylim=(0, 1),
                title=f"{pdb} · {len(rows)} poses",
            )
        fig.colorbar(scatter, ax=axes.ravel(), label="Vina score (kcal/mol)")
        fig.savefig(args.results / "case_properties.png", dpi=200)


if __name__ == "__main__":
    main()
