"""Audits of archived MGDM samples. Run from the reproduction root on Linux."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from importlib.metadata import version
import json
from pathlib import Path
import re

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolAlign
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

BASE = Path("results/baseline-benchmark")
OUT = Path("results/revision-audit")
DATA = Path("data/crossdocked_pocket10")
CHECKS = ("bond_lengths", "bond_angles", "internal_steric_clash",
          "aromatic_ring_flatness", "non-aromatic_ring_non-flatness", "double_bond_flatness")
SEEDS = (102024, 202024, 302024)
RDLogger.DisableLog("rdApp.*")


def load(path):
    return json.loads(Path(path).read_text())


def save(name, data):
    path = OUT / f"{name}.json"
    path.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    print(path, flush=True)


def quantiles(values):
    values = np.asarray(values, dtype=float)
    return dict(n=len(values), mean=float(values.mean()) if len(values) else None,
                q25_median_q75=np.quantile(values, [.25, .50, .75]).tolist() if len(values) else [])


def split_data():
    import torch
    return torch.load("data/pocket2mol_split.pt", map_location="cpu", weights_only=True)


def read_pose(path):
    return Chem.SDMolSupplier(str(path), removeHs=True, sanitize=True)[0]


def mmff_drop(mol):
    if mol is None:
        return None
    try:
        pose = Chem.AddHs(mol, addCoords=True)
        props = AllChem.MMFFGetMoleculeProperties(pose, mmffVariant="MMFF94")
        if props is None:
            return None
        ff = AllChem.MMFFGetMoleculeForceField(pose, props)
        if ff is None:
            return None
        e0 = ff.CalcEnergy()
        status = ff.Minimize(maxIts=500)
        delta = e0 - ff.CalcEnergy()
        return float(delta) if status == 0 and np.isfinite(delta) and delta >= -1e-5 else None
    except (ValueError, RuntimeError):
        return None


def geometry_file(task):
    label, pocket, path = task
    import pandas as pd
    from posebusters import PoseBusters
    molecules = tuple(Chem.SDMolSupplier(str(path), removeHs=True, sanitize=True))
    if not molecules:
        return []
    assert all(mol is not None and mol.GetNumConformers() == 1 for mol in molecules), path
    config = PoseBusters("mol").config
    config["modules"] = [module for module in config["modules"] if module["function"] != "energy_ratio"]
    result = PoseBusters(config).bust(molecules, full_report=False)
    assert len(result) == len(molecules), path
    rows = []
    for mol, values in zip(molecules, result.to_dict(orient="records"), strict=True):
        checks = {key: None if pd.isna(value) else bool(value) for key, value in values.items()}
        assert set(CHECKS) <= checks.keys(), path
        e_drop = mmff_drop(mol)
        rows.append(dict(group=label, pocket=pocket,
                         sample=mol.GetIntProp("sample") if mol.HasProp("sample") else 0,
                         **checks, energy_drop=e_drop, heavy_atoms=mol.GetNumHeavyAtoms()))
    return rows


def geometry(workers, limit=None):
    raw = sorted((BASE / "score").glob("[0-9][0-9][0-9]/generated.sdf"))[:limit]
    assert len(raw) == (limit or 100)
    test = split_data()["test"]
    tasks = [("mgdm", int(p.parent.name), p) for p in raw]
    tasks += [("reference", i, DATA / path[1]) for i, path in enumerate(test[:limit])]
    with ProcessPoolExecutor(workers) as pool:
        groups = list(pool.map(geometry_file, tasks))
    rows = [row for group in groups for row in group]
    details = {"posebusters": version("posebusters"), "rdkit": version("rdkit"),
               "checks": "mol preset excluding energy_ratio", "mmff_max_iterations": 500}
    for label in ("mgdm", "reference"):
        block = [row for row in rows if row["group"] == label]
        def breakdown(key):
            passes = sum(row[key] is True for row in block)
            fails = sum(row[key] is False for row in block)
            return dict(pass_=passes, fail=fails, missing=len(block)-passes-fails)
        details[label] = dict(n=len(block), checks={key: breakdown(key) for key in CHECKS},
                              all_three_geometry_pass=sum(all(row[key] is True for key in CHECKS[:3])
                                                          for row in block),
                              all_reported_checks_pass=sum(all(row[key] is True for key in row
                                                          if key not in {"group", "pocket", "sample",
                                                                         "energy_drop", "heavy_atoms"})
                                                           for row in block),
                              mmff_drop_kcal_mol=quantiles([row["energy_drop"] for row in block
                                                            if row["energy_drop"] is not None]),
                              mmff_drop_per_heavy_atom=quantiles([row["energy_drop"]/row["heavy_atoms"]
                                    for row in block if row["energy_drop"] is not None]))
    suffix = "-pilot" if limit else ""
    with (OUT / f"posebusters-rows{suffix}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    save(f"posebusters{suffix}", details)


def pdbqt_atoms(lines):
    result = {}
    for line in lines.splitlines():
        if line.startswith(("ATOM  ", "HETATM")) and line.split()[-1] not in {"H", "HD", "HS"}:
            serial = int(line[6:11])
            if serial in result:
                raise ValueError("Repeated heavy atom serial")
            result[serial] = [float(line[offset:offset+8]) for offset in (30, 38, 46)]
    return result


def reference_redock(vina, mol, pdbqt, exhaustiveness):
    coords = mol.GetConformer().GetPositions()
    initial = pdbqt_atoms(pdbqt)
    serials = list(initial)
    if len(serials) != len(coords):
        raise ValueError("PDBQT heavy atom count changed")
    distances = cdist(coords, np.asarray(list(initial.values())))
    atom_indices, column_indices = linear_sum_assignment(distances)
    if distances[atom_indices, column_indices].max() > .01:
        raise ValueError("PDBQT atom coordinates could not be matched")
    vina.set_ligand_from_string(pdbqt)
    vina.dock(exhaustiveness=exhaustiveness, n_poses=1)
    docked = pdbqt_atoms(vina.poses(n_poses=1))
    if set(docked) != set(initial):
        raise ValueError("Heavy atom serials changed during docking")
    mapped = Chem.Mol(mol)
    for index, column in zip(atom_indices, column_indices, strict=True):
        mapped.GetConformer().SetAtomPosition(int(index), docked[serials[column]])
    return float(vina.energies(n_poses=1)[0, 0]), float(rdMolAlign.CalcRMS(mapped, mol, maxMatches=10000))


def dock_pocket(task):
    from reproduction.docking import grid_box, ligand_pdbqt, receptor_pdbqt
    from vina import Vina
    index, protein, ligand, sample_dir, out_receptor = task
    rows = []
    ref = read_pose(ligand)
    receptor_pdbqt(protein, out_receptor)
    center, size = grid_box(ref)
    vina = Vina(sf_name="vina", cpu=1, seed=271828+index, verbosity=0)
    vina.set_receptor(str(out_receptor))
    vina.compute_vina_maps(center=center.tolist(), box_size=size.tolist())
    poses = [(None, ref)]
    if sample_dir:
        poses += [(mol.GetIntProp("sample"), mol) for mol in
                  Chem.SDMolSupplier(str(sample_dir / "generated.sdf"), removeHs=True, sanitize=True)]
    for sample, mol in poses:
        row = {"pocket": index, "sample": sample}
        pdbqt = None
        try:
            pdbqt = ligand_pdbqt(mol)
            vina.set_ligand_from_string(pdbqt)
            row["in_situ"] = float(vina.score()[0])
            row["local_min"] = float(vina.optimize()[0])
        except (RuntimeError, ValueError, TypeError) as error:
            row["error"] = str(error).splitlines()[0]
        if sample is None and pdbqt is not None:
            try:
                row["ref_global"], row["ref_rmsd"] = reference_redock(vina, mol, pdbqt, 8)
            except (RuntimeError, ValueError, TypeError) as error:
                row["ref_error"] = str(error).splitlines()[0]
        rows.append(row)
    return rows


def docking(workers, limit=None):
    data = split_data()
    target = OUT / "receptors"
    target.mkdir(exist_ok=True)
    tasks = [(i, DATA / protein, DATA / ligand, BASE / "score" / f"{i:03d}",
              target / f"{i:03d}.pdbqt") for i, (protein, ligand) in enumerate(data["test"][:limit])]
    from reproduction.cases import CASES
    tasks += [(100+i, Path(f"data/cases/{pdb}-pocket.pdb"),
               Path(f"data/cases/raw/{pdb}-{component}.sdf"), None, target / f"{pdb}.pdbqt")
              for i, (pdb, _, component, _) in enumerate(CASES)]
    with ProcessPoolExecutor(workers) as pool:
        groups = list(pool.map(dock_pocket, tasks))
    rows = [row for group in groups for row in group]
    with (BASE / "unidock/molecules.csv").open() as stream:
        global_scores = {(int(row["pocket"]), int(row["sample"])): float(row["vina"])
                         for row in csv.DictReader(stream) if row.get("vina")}
    candidates = [row for row in rows if row["sample"] is not None]
    for row in candidates:
        row["unidock_global"] = global_scores.get((row["pocket"], row["sample"]))
    refs = [row for row in rows if row["sample"] is None]
    test_refs = [row for row in refs if row["pocket"] < 100]
    paired = [row for row in candidates if all(row.get(key) is not None
                                              for key in ("in_situ", "local_min", "unidock_global"))]
    def stage_summaries(block):
        return {key: quantiles([row[key] for row in block if row.get(key) is not None])
                for key in ("in_situ", "local_min", "unidock_global", "ref_global", "ref_rmsd")}
    suffix = "-pilot" if limit else ""
    with (OUT / f"vina-modes-rows{suffix}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted(set().union(*rows)))
        writer.writeheader()
        writer.writerows(rows)
    save(f"vina-modes{suffix}", dict(vina=version("vina"), samples=len(candidates), test_references=len(test_refs),
                  generated=stage_summaries(candidates), paired=stage_summaries(paired),
                  paired_local_minus_input=quantiles([r["local_min"] - r["in_situ"] for r in paired]),
                  test_reference=stage_summaries(test_refs),
                  refs_below_two_angstrom=sum(row.get("ref_rmsd", np.inf) < 2 for row in test_refs),
                  case_refs=[row for row in refs if row["pocket"] >= 100],
                  failed_ref=[row for row in test_refs if row.get("ref_error")]))


def contact_populations(case_results):
    from reproduction.cases import CASES
    from reproduction.case_report import atom_positions, contacts
    results = {}
    for index, (pdb, _, component, _) in enumerate(CASES):
        folder = case_results / f"{index:03d}"
        metric = load(folder / "metrics.json")
        rows = metric["rows"]
        protein, residues = atom_positions(Path(f"data/cases/{pdb}-pocket.pdb"))
        ref = read_pose(Path(f"data/cases/raw/{pdb}-{component}.sdf"))
        truth = set(contacts(protein, residues, ref.GetConformer().GetPositions(), 4.0))
        assert len(rows) == 400 and truth
        scored = [row for row in rows if row.get("vina") is not None]
        measured = []
        counts = Counter()
        for row in scored:
            path = folder / f"docked-{row['sample']:03d}.pdbqt"
            if not path.is_file():
                continue
            ligand = np.asarray(list(pdbqt_atoms(path.read_text().split("ENDMDL")[0]).values()))
            if not len(ligand):
                continue
            found = set(contacts(protein, residues, ligand, 4.0))
            shared = truth & found
            counts.update(found)
            measured.append((len(shared), len(shared) / len(truth), len(shared) / len(truth | found)))
        stats = {key: quantiles([row[key] for row in rows if row.get(key) is not None])
                 for key in ("qed", "sa", "vina")}
        stats.update(attempts=len(rows), valid=sum(row["valid"] for row in rows),
                     connected=sum(bool(row.get("connected")) for row in rows), scored=len(scored),
                     measured=len(measured), reference_contacts=sorted(truth),
                     shared=quantiles([row[0] for row in measured]), recall=quantiles([row[1] for row in measured]),
                     jaccard=quantiles([row[2] for row in measured]), at_least_one=sum(r[0] > 0 for r in measured),
                     half_or_more=sum(r[1] >= .5 for r in measured), residue_contacts=dict(sorted(counts.items())))
        results[pdb] = stats
    return results


def bootstrap(path):
    with path.open() as stream:
        groups = [[] for _ in range(100)]
        for row in csv.DictReader(stream):
            groups[int(row["pocket"])].append(row)
    assert all(len(rows) == 50 for rows in groups), path
    draws = np.random.default_rng(271828).integers(0, 100, size=(10000, 100))
    results = {}
    for key in ("valid", "connected", "vina", "qed", "sa", "sim_ref"):
        groups_values = [[float(row[key] == "True") if key in ("valid", "connected")
                          else float(row[key]) for row in group if key in ("valid", "connected") or row.get(key)]
                         for group in groups]
        per_pocket = [float(np.mean(vals)) for vals in groups_values if vals]
        if not per_pocket:
            continue
        counts = np.array([len(vals) for vals in groups_values])
        sums = np.array([sum(vals) for vals in groups_values])
        intervals = np.quantile(sums[draws].sum(axis=1) / counts[draws].sum(axis=1), [.025, .975])
        results[key] = dict(n=int(counts.sum()), value=float(sums.sum()/counts.sum()),
                            percentile_95=intervals.tolist(), pocket_means=quantiles(per_pocket))
    return results


def descriptive():
    save("pocket-bootstrap", {"raw_2024_redock": bootstrap(BASE / "unidock/molecules.csv"),
         **{f"raw_{seed}_as_archived": bootstrap(
             Path(f"results/optimization/proposals/{seed}/score/molecules.csv")) for seed in SEEDS},
         **{f"calibrated_{seed}_redock": bootstrap(
             Path(f"results/optimization/verified-fp520/{seed}/unidock/molecules.csv")) for seed in SEEDS}})
    save("case-contacts-population", {"raw_2024": contact_populations(BASE / "cases-unidock"),
          **{f"calibrated_{seed}": contact_populations(
              Path(f"results/optimization/verified-fp520/{seed}/cases/unidock")) for seed in SEEDS}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", choices=("geometry", "docking", "descriptive"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.analysis == "descriptive":
        descriptive()
    else:
        {"geometry": geometry, "docking": docking}[args.analysis](args.workers, args.limit)


if __name__ == "__main__":
    main()
