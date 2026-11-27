"""Assemble editable molecular graphs around MGDM's sampled atomic shapes."""

import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path

from easydict import EasyDict
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Lipinski, rdMolTransforms
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist, pdist

from reproduction.cases import CASES, prepare_case
from reproduction.evaluate import canonical, evaluate_pocket, properties, read_molecule, reconstruct, write_json
from reproduction.sample import CROSSDOCKED_ELEMENTS, save_samples, sha256
from reproduction.train import training_validation_split
from utils.datasets import get_dataset


def shape_descriptor(points):
    center = points - points.mean(axis=0)
    radii = np.linalg.eigvalsh(center.T @ center / len(points)).clip(min=0)
    pair_distances = pdist(points)
    return np.concatenate((
        [len(points), np.sqrt(radii.sum())],
        np.sqrt(radii),
        np.quantile(pair_distances, [0.1, 0.25, 0.5, 0.75, 0.9]),
    ))


def get_members(args):
    return get_dataset(EasyDict(type="pl", name="crossdock", path=str(args.data_root), split=str(args.split)))


def fit(args):
    dataset, splits = get_members(args)
    train, _ = training_validation_split(dataset, splits["train"].indices, 512, args.seed)
    names = {i: name[1] for name, i in dataset.name2id.items()}
    rng = np.random.default_rng(args.seed)
    indices = rng.choice(train, min(args.complexes, len(train)), replace=False)
    rows, seen = [], set()
    for index in indices:
        name = names[int(index)]
        try:
            mol = read_molecule(args.data_root / name)
            if mol.GetNumAtoms() < 6 or len(Chem.GetMolFrags(mol)) != 1:
                continue
            if any(atom.GetAtomicNum() not in CROSSDOCKED_ELEMENTS for atom in mol.GetAtoms()):
                continue
            smiles = Chem.MolToSmiles(mol, isomericSmiles=False)
            if smiles in seen:
                continue
            points = mol.GetConformer().GetPositions()
            if not np.isfinite(points).all():
                continue
            rows.append({
                "ligand": name, "shape": shape_descriptor(points).tolist(),
                "rings": mol.GetRingInfo().NumRings(), **properties(mol),
            })
            seen.add(smiles)
        except (RuntimeError, ValueError, OSError, IndexError):
            continue
    if not rows:
        raise ValueError("No valid training conformers for the template library")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, {"seed": args.seed, "training_split_sha256": sha256(args.split), "templates": rows})
    print(f"Template library contains {len(rows):,} distinct training compounds", flush=True)


@lru_cache(maxsize=512)
def load_template(path):
    return read_molecule(path)


def edit_template(source, rng, carbon_substitutions=False):
    candidates = []
    oxygen, nitrogen, fluorine, chlorine, carbon = 8, 7, 9, 17, 6
    for atom in source.GetAtoms():
        element = atom.GetAtomicNum()
        if atom.GetIsAromatic() and element == carbon and atom.GetTotalNumHs() == 1:
            candidates.append((atom.GetIdx(), nitrogen, "replace"))
        if element in (fluorine, chlorine) and atom.GetDegree() == 1:
            candidates.append((atom.GetIdx(), oxygen, "replace"))
        if atom.GetFormalCharge() == 0 and atom.GetTotalNumHs() > 0 and element == carbon:
            candidates.append((atom.GetIdx(), oxygen, "add"))
            if carbon_substitutions:
                candidates.extend((atom.GetIdx(), replacement, "add") for replacement in (carbon, fluorine))
        if atom.GetFormalCharge() == 0 and atom.GetTotalNumHs() > 0 and element in (nitrogen, oxygen) and not atom.GetIsAromatic():
            candidates.append((atom.GetIdx(), carbon, "add"))
    if not candidates:
        return None
    for choice in rng.permutation(len(candidates))[:6]:
        idx, element, mode = candidates[int(choice)]
        mol = Chem.RWMol(source)
        anchor = mol.GetAtomWithIdx(idx)
        if mode == "replace":
            anchor.SetAtomicNum(element)
            anchor.SetNumExplicitHs(0)
            anchor.SetNoImplicit(element == nitrogen)
        else:
            if anchor.GetNumExplicitHs():
                anchor.SetNumExplicitHs(anchor.GetNumExplicitHs() - 1)
            new = mol.AddAtom(Chem.Atom(element))
            mol.AddBond(idx, new, Chem.BondType.SINGLE)
            conf = mol.GetConformer()
            positions = conf.GetPositions()
            origin = positions[idx]
            neighbors = [positions[atom.GetIdx()] for atom in anchor.GetNeighbors() if atom.GetIdx() != new]
            directions = origin - np.asarray(neighbors)
            direction = (directions / np.linalg.norm(directions, axis=1, keepdims=True).clip(min=1e-6)).sum(axis=0)
            if np.linalg.norm(direction) < 1e-6:
                direction = rng.normal(size=3)
            direction /= np.linalg.norm(direction)
            bond_length = {oxygen: 1.43, fluorine: 1.36}.get(element, 1.50)
            conf.SetAtomPosition(new, (origin + bond_length * direction).tolist())
        try:
            Chem.SanitizeMol(mol)
            Chem.RemoveStereochemistry(mol)
            return mol.GetMol()
        except ValueError:
            continue
    return None


def pose_cost(positions, target, protein):
    distance = cdist(positions, target)
    clashes = np.maximum(0.0, 2.1 - cdist(positions, protein).min(axis=1))
    return (distance.min(axis=0).mean() + distance.min(axis=1).mean()) / 2 + 2 * np.mean(clashes**2)


def set_positions(conformer, positions):
    for index, position in enumerate(positions):
        conformer.SetAtomPosition(index, position.tolist())


def place_molecule(mol, target, protein, torsion_weight=0.0):
    conf = mol.GetConformer()
    positions = conf.GetPositions()
    source = positions - positions.mean(axis=0)
    target_mean = target.mean(axis=0)
    orient_source = np.linalg.svd(source, full_matrices=False)[2].T
    orient_target = np.linalg.svd(target - target_mean, full_matrices=False)[2].T
    best, cost = None, float("inf")
    for x, y in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        signs = np.array([x, y, x * y * np.sign(np.linalg.det(orient_source) * np.linalg.det(orient_target))])
        fitted = source @ (orient_source * signs) @ orient_target.T + target_mean
        score = pose_cost(fitted, target, protein)
        if score < cost:
            best, cost = fitted, score
    set_positions(conf, best)
    if torsion_weight:
        left, right = linear_sum_assignment(cdist(best, target))
        matched = dict(zip(left.tolist(), right.tolist()))
        target_conf = Chem.Conformer(len(target))
        set_positions(target_conf, target)
        for left, right in mol.GetSubstructMatches(Lipinski.RotatableBondSmarts):
            first = next((atom.GetIdx() for atom in mol.GetAtomWithIdx(left).GetNeighbors()
                          if atom.GetIdx() != right and atom.GetIdx() in matched), None)
            last = next((atom.GetIdx() for atom in mol.GetAtomWithIdx(right).GetNeighbors()
                         if atom.GetIdx() != left and atom.GetIdx() in matched), None)
            if first is None or last is None or left not in matched or right not in matched:
                continue
            ids = (first, left, right, last)
            try:
                desired = rdMolTransforms.GetDihedralDeg(target_conf, *(matched[i] for i in ids))
                current = rdMolTransforms.GetDihedralDeg(conf, *ids)
                delta = (desired - current + 180) % 360 - 180
                if not np.isfinite(delta):
                    continue
                rdMolTransforms.SetDihedralDeg(conf, *ids, current + torsion_weight * delta)
            except (ValueError, RuntimeError):
                set_positions(conf, best)
                continue
            changed = conf.GetPositions()
            changed += target_mean - changed.mean(axis=0)
            score = pose_cost(changed, target, protein) if np.isfinite(changed).all() else float("inf")
            if score < cost:
                best, cost = changed, score
            set_positions(conf, best)
    return mol


def assemble(args):
    prior = json.loads(args.library.read_text(encoding="utf-8"))
    manifest = json.loads((args.samples / "manifest.json").read_text(encoding="utf-8"))
    if args.structures:
        cases = [(case[0], *prepare_case(args.structures, *case)) for case in CASES]
        pockets = [(name, pocket) for name, _, _, pocket in cases]
    else:
        if manifest["settings"]["split_sha256"] != sha256(args.split):
            raise ValueError("The shape samples and pocket split do not match")
        _, subsets = get_members(args)
        pockets = [(f"{i:03d}", pocket) for i, pocket in enumerate(subsets["test"])]
    templates = prior["templates"]
    shapes = np.asarray([row["shape"] for row in templates])
    spread = shapes.std(axis=0).clip(min=0.05)
    index = cKDTree(shapes / spread)
    args.output.mkdir(parents=True, exist_ok=True)
    combined = {
        **manifest,
        "settings": {
            **manifest["settings"], "template_library_sha256": sha256(args.library),
            "template_qed_weight": args.qed_weight, "template_neighbors": args.neighbors,
            "template_draws_limit": args.draws, "scaffold_guidance": args.scaffold_guidance,
            "molecular_graphs": "per_pocket_sdf",
        },
    }
    if args.scaffold_strength != 1.0:
        combined["settings"]["scaffold_strength"] = args.scaffold_strength
    if args.torsion_weight:
        combined["settings"]["torsion_weight"] = args.torsion_weight
    if args.structures:
        combined["settings"]["docking"] = "none"
    if args.source_evaluation:
        metadata = args.source_evaluation / ("manifest.json" if args.structures else "evaluation.json")
        parameters = json.loads(metadata.read_text(encoding="utf-8"))
        if args.structures:
            parameters = parameters["settings"]
        if any(parameters.get(key) != value for key, value in manifest["settings"].items()):
            raise ValueError("The source evaluation used different sampling settings")
        combined["settings"]["refine_valid_proposals"] = str(args.source_evaluation.resolve())
    manifest_path = args.output / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != combined:
        raise ValueError("Existing output uses a different template library or configuration")
    write_json(manifest_path, combined)
    seen_compounds = set()
    usage = Counter()
    for pocket_index, (base, pocket) in enumerate(pockets):
        output = args.output / f"{base}.npz"
        sdf = args.output / f"{base}.sdf"
        if output.exists():
            if args.draws > 1 and sdf.stat().st_size:
                for mol in Chem.SDMolSupplier(str(sdf)):
                    if mol is not None:
                        seen_compounds.add(canonical(mol))
                        if mol.HasProp("training_template"):
                            usage[mol.GetProp("training_template")] += 1
            continue
        rng = np.random.default_rng(manifest["settings"]["seed"] + pocket_index)
        with np.load(args.samples / f"{base}.npz", allow_pickle=False) as raw:
            counts, coords, categories = raw["counts"], raw["positions"], raw["categories"]
        raw_points = np.split(coords, counts.cumsum()[:-1])
        raw_classes = np.split(categories, counts.cumsum()[:-1])
        eligible = None
        source_rows, source_rings = {}, {}
        if args.source_evaluation:
            source_dir = args.source_evaluation / f"{pocket_index:03d}"
            record = json.loads((source_dir / "metrics.json").read_text(encoding="utf-8"))
            if len(record["rows"]) != len(counts) or any(
                row["sample"] != i or row["atoms"] != counts[i] for i, row in enumerate(record["rows"])
            ):
                raise ValueError(f"Source evaluation does not correspond to the proposals for {base}")
            eligible = [row["valid"] for row in record["rows"]]
            if args.scaffold_guidance:
                source_rows = {row["sample"]: row for row in record["rows"]}
                graph_file = source_dir / "generated.sdf"
                if graph_file.stat().st_size:
                    for mol in Chem.SDMolSupplier(str(graph_file)):
                        if mol is not None:
                            source_rings[mol.GetIntProp("sample")] = mol.GetRingInfo().NumRings()
        atom_counts, positions, elements = [], [], []
        selected = 0
        protein = pocket.protein_pos.numpy()
        staging = sdf.with_suffix(".tmp")
        with Chem.SDWriter(str(staging)) as writer:
            for attempt, (points, labels) in enumerate(zip(raw_points, raw_classes)):
                output_points, output_labels = points, labels
                allowed = eligible is None or eligible[attempt]
                mol = None
                if allowed and len(points) >= 3 and np.isfinite(points).all():
                    distance, pool = index.query(shape_descriptor(points) / spread, k=min(args.neighbors, len(templates)))
                    pool, distance = np.atleast_1d(pool), np.atleast_1d(distance)
                    nearby = [templates[i] for i in pool]
                    weights = -distance + args.qed_weight * np.array([row["qed"] for row in nearby])
                    if args.scaffold_guidance and attempt in source_rings:
                        row = source_rows[attempt]
                        for name, estimate, fraction, penalty in (
                            ("rings", source_rings[attempt], 0.5, 0.8),
                            ("sa", row["sa"], 0.5, 3.0),
                            ("logp", row["logp"], 0.25, 0.25),
                        ):
                            values = np.array([item[name] for item in nearby])
                            target = (1 - fraction) * values.mean() + fraction * estimate
                            weights -= args.scaffold_strength * penalty * np.abs(values - target)
                    if args.draws > 1:
                        weights -= 0.75 * np.log1p([usage[row["ligand"]] for row in nearby])
                    probs = np.exp(weights - weights.max())
                    for draw in range(1, args.draws + 1):
                        template = templates[int(rng.choice(pool, p=probs / probs.sum()))]
                        candidate = edit_template(load_template(args.data_root / template["ligand"]), rng)
                        if candidate is None:
                            continue
                        candidate.SetProp("training_template", template["ligand"])
                        candidate.SetIntProp("template_draws", draw)
                        mol = candidate
                        if args.draws == 1 or canonical(mol) not in seen_compounds:
                            break
                    if mol is not None:
                        mol = place_molecule(mol, points, protein, args.torsion_weight)
                        if args.draws > 1:
                            usage[mol.GetProp("training_template")] += 1
                        selected += 1
                if mol is None and allowed and eligible is not None:
                    mol, _ = reconstruct(points, labels, CROSSDOCKED_ELEMENTS)
                if mol is not None:
                    if args.draws > 1:
                        seen_compounds.add(canonical(mol))
                    mol.SetIntProp("sample", attempt)
                    writer.write(mol)
                    output_points = mol.GetConformer().GetPositions().astype(np.float32)
                    output_labels = np.asarray([
                        CROSSDOCKED_ELEMENTS.index(atom.GetAtomicNum()) for atom in mol.GetAtoms()
                    ], dtype=np.int8)
                atom_counts.append(len(output_points))
                positions.append(output_points)
                elements.append(output_labels)
        staging.replace(sdf)
        save_samples(output, np.asarray(atom_counts), np.concatenate(positions), np.concatenate(elements))
        print(f"Pocket {pocket_index + 1}: {selected}/{len(counts)} assembled molecular graphs", flush=True)
    if args.structures:
        for i, (name, protein, ligand, _) in enumerate(cases):
            evaluate_pocket((i, protein, ligand, args.output / f"{name}.npz", args.output, combined["settings"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    library = commands.add_parser("fit")
    library.add_argument("--complexes", type=int, default=16000)
    library.add_argument("--seed", type=int, default=2024)
    generation = commands.add_parser("assemble")
    generation.add_argument("--samples", type=Path, required=True)
    generation.add_argument("--library", type=Path, required=True)
    generation.add_argument("--qed-weight", type=float, default=2.0)
    generation.add_argument("--neighbors", type=int, default=24)
    generation.add_argument("--draws", type=int, default=1)
    generation.add_argument("--scaffold-guidance", action="store_true",
                            help="Use ring counts and properties of the original reconstructed proposals")
    generation.add_argument("--scaffold-strength", type=float, default=1.0)
    generation.add_argument("--torsion-weight", type=float, default=0.0,
                            help="Align flexible torsions toward the sampled shape")
    generation.add_argument("--structures", type=Path, help="Use the four named case pockets")
    generation.add_argument("--source-evaluation", type=Path,
                            help="Refine the proposals with successful RDKit reconstructions")
    for command in (library, generation):
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--data-root", type=Path, required=True)
        command.add_argument("--split", type=Path, required=True)
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.error")
    if args.command == "fit":
        fit(args)
    else:
        if min(args.neighbors, args.draws) < 1:
            parser.error("Template neighbors and draw count must be positive")
        if not np.isfinite(args.scaffold_strength) or args.scaffold_strength < 0:
            parser.error("Scaffold strength must be finite and nonnegative")
        if not 0 <= args.torsion_weight <= 1:
            parser.error("Torsion weight must be between zero and one")
        if args.scaffold_guidance and not args.source_evaluation:
            parser.error("Scaffold guidance requires the source evaluation")
        assemble(args)


if __name__ == "__main__":
    main()
