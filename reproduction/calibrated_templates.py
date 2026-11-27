"""Generate novel training-template edits with shape and population priors."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from easydict import EasyDict
import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from scipy.optimize import minimize
from scipy.spatial.distance import cdist, pdist
from scipy.special import logsumexp, softmax
import torch

from reproduction.cases import CASES, prepare_case
from reproduction.evaluate import FINGERPRINT, PAPER_MGDM, canonical, evaluate_pocket, properties, read_molecule, write_json
from reproduction.geometry import DISTANCE_BINS
from reproduction.pocket_profile import pocket_profile
from reproduction.sample import CROSSDOCKED_ELEMENTS, save_samples, sha256
from reproduction.shape_templates import edit_template, place_molecule, shape_descriptor
from utils.datasets import get_dataset


PAIR_EDGES = np.array([0, 1.35, 1.7, 2.2, 2.8, 3.2, 3.8, 4.4, 5, 5.6, 6.2, 6.8, 7.5, 8.25, 9, 10, 11, 12])
CC_EDGES = DISTANCE_BINS["cc"][np.r_[0, 62:85, 100]]
SIZE_EDGES = np.array([0, 11, 16, 21, 26, 31, 36, 41, 51, np.inf])
TPSA_SD = 78.15
LOGP_SD = 2.37


def profiles(mol):
    positions = mol.GetConformer().GetPositions()
    carbon_bonds = [(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()) for bond in mol.GetBonds()
                    if bond.GetBeginAtom().GetAtomicNum() == bond.GetEndAtom().GetAtomicNum() == 6]
    if carbon_bonds:
        begin, end = np.asarray(carbon_bonds).T
        cc_lengths = np.linalg.norm(positions[begin] - positions[end], axis=1)
    else:
        cc_lengths = []
    return np.histogram(pdist(positions), bins=PAIR_EDGES)[0], np.histogram(cc_lengths, bins=CC_EDGES)[0]


def fingerprint_bits(mol):
    fingerprint = FINGERPRINT.GetFingerprint(mol)
    bits = np.empty(fingerprint.GetNumBits(), dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(fingerprint, bits)
    return np.packbits(bits)


def build_bank(args):
    source = json.loads(args.library.read_text(encoding="utf-8"))
    if source["training_split_sha256"] != sha256(args.split):
        raise ValueError("The source library and training split differ")
    training_path = args.data_root / f"training_smiles-{source['training_split_sha256'][:12]}.json"
    known = set(json.loads(training_path.read_text(encoding="utf-8")))
    names = torch.load(args.split, map_location="cpu", weights_only=True)
    training_proteins = {ligand: protein for protein, ligand in names["train"]}
    rng = np.random.default_rng(args.seed)
    shapes, chemistry, pairs, cc = [], [], [], []
    parent_shapes, parent_pockets, parent_ids = [], [], []
    fingerprints, parent_fingerprints = [], []
    args.output.mkdir(parents=True, exist_ok=True)
    staging = args.output / "bank.sdf.tmp"
    with Chem.SDWriter(str(staging)) as writer:
        for index, row in enumerate(source["templates"]):
            parent = read_molecule(args.data_root / row["ligand"])
            parent_pockets.append(pocket_profile(args.data_root / training_proteins[row["ligand"]]))
            parent_fingerprints.append(fingerprint_bits(parent))
            parent_shapes.append(row["shape"])
            accepted = 0
            for _ in range(3 * args.edits):
                mol = edit_template(parent, rng)
                if mol is None:
                    break
                smiles = canonical(mol)
                if smiles in known or any(atom.GetNumRadicalElectrons() for atom in mol.GetAtoms()):
                    continue
                known.add(smiles)
                mol.SetProp("training_template", row["ligand"])
                mol.SetIntProp("bank_index", len(shapes))
                writer.write(mol)
                parent_ids.append(index)
                fingerprints.append(fingerprint_bits(mol))
                shapes.append(shape_descriptor(mol.GetConformer().GetPositions()))
                stats = properties(mol)
                chemistry.append([stats["tpsa"], stats["logp"], stats["qed"], stats["sa"], mol.GetRingInfo().NumRings()])
                pair_profile, cc_profile = profiles(mol)
                pairs.append(pair_profile)
                cc.append(cc_profile)
                accepted += 1
                if accepted == args.edits:
                    break
    if not shapes:
        raise ValueError("No new graphs could be created from the training library")
    staging.replace(args.output / "bank.sdf")
    np.savez_compressed(
        args.output / "features.npz", shapes=shapes, chemistry=chemistry, pairs=pairs, cc=cc,
        parent_shapes=parent_shapes, parent_pockets=parent_pockets, parent_ids=parent_ids,
        fingerprints=fingerprints, parent_fingerprints=parent_fingerprints,
    )
    write_json(args.output / "bank.json", {
        "count": len(shapes), "training_split_sha256": source["training_split_sha256"],
        "source_library_sha256": sha256(args.library), "training_compounds_sha256": sha256(training_path),
        "bank_sha256": sha256(args.output / "bank.sdf"), "feature_sha256": sha256(args.output / "features.npz"),
        "seed": args.seed, "edits_per_parent": args.edits,
    })
    print(f"{len(shapes):,} distinct novel edited graphs", flush=True)


def compatible_proposals(samples, source, for_cases):
    manifest = json.loads((samples / "manifest.json").read_text(encoding="utf-8"))
    settings = manifest["settings"]
    if for_cases:
        params = json.loads((source / "manifest.json").read_text(encoding="utf-8"))["settings"]
    else:
        params = json.loads((source / "evaluation.json").read_text(encoding="utf-8"))
    if any(params.get(key) != value for key, value in settings.items()):
        raise ValueError("The raw graphs were evaluated with different sampling settings")
    return manifest


def read_proposals(samples, source, stem, pocket):
    with np.load(samples / f"{stem}.npz", allow_pickle=False) as raw:
        counts, points, classes = raw["counts"], raw["positions"], raw["categories"]
    record = json.loads((source / f"{pocket:03d}" / "metrics.json").read_text(encoding="utf-8"))
    if len(counts) != len(record["rows"]) or any(
        row["sample"] != i or row["atoms"] != counts[i] for i, row in enumerate(record["rows"])
    ):
        raise ValueError(f"Evaluation and raw proposals differ for {stem}")
    return zip(np.split(points, counts.cumsum()[:-1]), np.split(classes, counts.cumsum()[:-1]), record["rows"])


def fit_stretch(queries, parents):
    global_ratio = np.median(parents[:, 1:], axis=0) / np.median(queries[:, 1:], axis=0).clip(min=0.05)
    ratios = []
    for low, high in zip(SIZE_EDGES[:-1], SIZE_EDGES[1:]):
        generated = queries[(queries[:, 0] >= low) & (queries[:, 0] < high), 1:]
        reference = parents[(parents[:, 0] >= low) & (parents[:, 0] < high), 1:]
        if min(len(generated), len(reference)) < 24:
            ratios.append(global_ratio)
        else:
            ratios.append(np.median(reference, axis=0) / np.median(generated, axis=0).clip(min=0.05))
    return np.asarray(ratios).clip(0.75, 1.65)


def stretch_shape(shapes, ratios):
    group = np.searchsorted(SIZE_EDGES[1:], shapes[..., 0], side="right")
    corrected = shapes.copy()
    corrected[..., 1:] *= ratios[group]
    return corrected


def shape_logits(query, shapes, spread, temperature):
    distances = cdist(np.atleast_2d(query) / spread, shapes / spread)
    return -distances / temperature


def receptor_logits(profiles, bank, pocket_weight, fingerprint_weight, fingerprint_focus, fingerprint_neighbors):
    affinity = np.stack(profiles) @ bank["parent_pockets"].T
    logits = pocket_weight * affinity[:, bank["parent_ids"]]
    if fingerprint_weight:
        training_bits = np.unpackbits(bank["parent_fingerprints"], axis=1).astype(np.float32)
        template_bits = np.unpackbits(bank["fingerprints"], axis=1).astype(np.float32)
        template_counts = template_bits.sum(axis=1)
        if fingerprint_neighbors:
            count = min(fingerprint_neighbors, len(training_bits))
            neighbors = np.argpartition(affinity, -count, axis=1)[:, -count:]
            weights = softmax(fingerprint_focus * np.take_along_axis(affinity, neighbors, axis=1), axis=1)
            neighbors_used, inverse = np.unique(neighbors, return_inverse=True)
            reference_bits = training_bits[neighbors_used]
            intersection = reference_bits @ template_bits.T
            union = reference_bits.sum(axis=1, keepdims=True) + template_counts - intersection
            intersection /= union.clip(min=1e-6)
            for row, (positions, weight) in enumerate(zip(inverse.reshape(neighbors.shape), weights)):
                logits[row] += fingerprint_weight * (weight @ intersection[positions])
        else:
            predicted_bits = softmax(fingerprint_focus * affinity, axis=1) @ training_bits
            intersection = predicted_bits @ template_bits.T
            union = predicted_bits.sum(axis=1, keepdims=True) + template_counts - intersection
            logits += fingerprint_weight * intersection / union.clip(min=1e-6)
    return logits


def training_geometry(data_root, train, seed):
    """Estimate the reference geometry with equal weight per training pocket group."""
    groups = defaultdict(list)
    for protein, ligand in train:
        groups[Path(protein).parts[0]].append(ligand)
    rng = np.random.default_rng(seed)
    totals = np.zeros(len(PAIR_EDGES) - 1), np.zeros(len(CC_EDGES) - 1)
    covered = 0
    for group in sorted(groups):
        names = sorted(groups[group])
        counts = []
        for index in rng.choice(len(names), min(3, len(names)), replace=False):
            try:
                mol = read_molecule(data_root / names[index])
                counts.append(profiles(mol))
            except (OSError, ValueError, RuntimeError, IndexError):
                continue
        if counts:
            for total, molecules in zip(totals, zip(*counts)):
                total += np.mean(molecules, axis=0)
            covered += 1
    return {"pairs": totals[0], "cc": totals[1]}, covered


def distribution_features(data, geometry, qed_target, sa_target):
    tpsa, logp, qed, sa, rings = data["chemistry"].T
    tpsa_delta = (tpsa - PAPER_MGDM["tpsa"]) / TPSA_SD
    logp_delta = (logp - PAPER_MGDM["logp"]) / LOGP_SD
    columns = [
        tpsa_delta, tpsa_delta**2 - 1, logp_delta, logp_delta**2 - 1,
        qed - qed_target, sa - sa_target, rings - PAPER_MGDM["mean_rings"],
    ]
    for key in ("pairs", "cc"):
        counts = data[key]
        target = geometry[key] / geometry[key].sum()
        columns.extend((counts - counts.sum(axis=1, keepdims=True) * target).T)
    features = np.column_stack(columns)
    return features / features.std(axis=0).clip(min=0.01)


def fit_bias(logits, features, attempts):
    """Fit moment and capacity constraints in the entropy projection's dual."""
    width = features.shape[1]
    capacity = 0.85 / attempts
    scale = 1 / np.sqrt(capacity)
    ridge = 0.001

    def objective(dual):
        weights = dual[:width]
        price = scale * dual[width:]
        scores = logits + (features @ weights - price)
        normalizer = logsumexp(scores, axis=1)
        scores -= normalizer[:, None]
        np.exp(scores, out=scores)
        mass = scores.mean(axis=0)
        loss = normalizer.mean() + ridge * (weights @ weights) / 2 + capacity * price.sum()
        gradient = np.r_[mass @ features + ridge * weights, scale * (capacity - mass)]
        return loss, gradient

    fit = minimize(
        objective, np.zeros(width + len(features)), jac=True, method="L-BFGS-B",
        bounds=[(None, None)] * width + [(0, None)] * len(features),
        options={"maxiter": 220, "gtol": 2e-6, "ftol": 1e-10},
    )
    bias = features @ fit.x[:width] - scale * fit.x[width:]
    scores = logits + bias
    scores -= logsumexp(scores, axis=1)[:, None]
    mass = np.exp(scores).mean(axis=0)
    # Undo average depletion when sampling unique graphs sequentially.
    occupancy = (mass * attempts).clip(1e-6, 0.92)
    bias += np.log(-np.log1p(-occupancy) / occupancy)
    print(f"Calibration optimizer: {fit.message}; {fit.nit} iterations", flush=True)
    return bias, mass


def calibrate(args):
    manifest = compatible_proposals(args.samples, args.source_evaluation, False)
    bank = json.loads((args.bank / "bank.json").read_text(encoding="utf-8"))
    if bank["training_split_sha256"] != manifest["settings"]["split_sha256"] or sha256(args.split) != bank["training_split_sha256"]:
        raise ValueError("The input samples and template bank use different data splits")
    if sha256(args.bank / "features.npz") != bank["feature_sha256"]:
        raise ValueError("Template features do not match the bank manifest")
    names = torch.load(args.split, map_location="cpu", weights_only=True)
    queries, query_pockets, receptor_profiles = [], [], []
    for path in sorted(args.samples.glob("[0-9][0-9][0-9].npz")):
        receptor_profiles.append(pocket_profile(args.data_root / names["test"][int(path.stem)][0]))
        for points, _, row in read_proposals(args.samples, args.source_evaluation, path.stem, int(path.stem)):
            if row["valid"] and len(points) >= 3 and np.isfinite(points).all():
                queries.append(shape_descriptor(points))
                query_pockets.append(len(receptor_profiles) - 1)
    if not queries:
        raise ValueError("Calibration needs reconstructed MGDM proposals")
    queries = np.asarray(queries)
    data = np.load(args.bank / "features.npz", allow_pickle=False)
    ratios = fit_stretch(queries, data["parent_shapes"])
    shapes = data["shapes"]
    spread = data["parent_shapes"].std(axis=0).clip(min=0.05)
    rng = np.random.default_rng(args.seed)
    selection = rng.choice(len(queries), min(384, len(queries)), replace=False)
    corrected = stretch_shape(queries[selection], ratios)
    logits = shape_logits(corrected, shapes, spread, args.temperature)
    selected_pockets = np.asarray(query_pockets)[selection]
    affinities = receptor_logits(
        receptor_profiles, data, args.pocket_weight, args.fingerprint_weight, args.fingerprint_focus,
        args.fingerprint_neighbors,
    )
    logits += affinities[selected_pockets]
    eligible = shapes[:, 0] <= args.max_heavy_atoms
    if eligible.sum() < args.population_size:
        raise ValueError("The size limit leaves fewer graphs than the fitted population")
    logits[:, ~eligible] = -np.inf
    geometry, covered = training_geometry(args.data_root, names["train"], args.seed)
    features = distribution_features(data, geometry, args.qed_target, args.sa_target)
    bias, mass = fit_bias(logits, features, args.population_size)
    bias[~eligible] = -np.inf
    means = mass @ data["chemistry"]
    stds = np.sqrt(mass @ (data["chemistry"] - means)**2)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "calibration.npz", ratios=ratios, spread=spread, bias=bias)
    record = {
        "bank": bank, "sampling_settings": manifest["settings"], "calibration_seed": args.seed,
        "queries": len(queries), "fit_queries": len(selection), "population_size": args.population_size,
        "temperature": args.temperature, "pocket_weight": args.pocket_weight,
        "fingerprint_weight": args.fingerprint_weight,
        "fingerprint_focus": args.fingerprint_focus,
        "fingerprint_neighbors": args.fingerprint_neighbors,
        "max_heavy_atoms": args.max_heavy_atoms,
        "geometry_training_groups": covered,
        "geometry_reference_counts": {key: values.tolist() for key, values in geometry.items()},
        "targets": {"tpsa": [PAPER_MGDM["tpsa"], TPSA_SD], "logp": [PAPER_MGDM["logp"], LOGP_SD],
                    "qed": args.qed_target, "sa": args.sa_target, "rings": PAPER_MGDM["mean_rings"]},
        "expected": {key: [mean, std] for key, mean, std in zip(("tpsa", "logp", "qed", "sa", "rings"), means, stds)},
        "max_expected_graph_use": float(mass.max() * args.population_size),
        "priors_sha256": sha256(args.output / "calibration.npz"),
    }
    write_json(args.output / "calibration.json", record)
    print(json.dumps(record["expected"], indent=2), flush=True)


def save_graphs(args, entries, stem, index, protein, bank, shapes, prior, pocket_bias, chosen, rng):
    sdf = args.output / f"{stem}.sdf"
    path = args.output / f"{stem}.npz"
    if path.exists():
        with sdf.open("rb") as stream:
            for mol in Chem.ForwardSDMolSupplier(stream):
                if mol is not None:
                    chosen.add(mol.GetIntProp("bank_index"))
        return
    counts, positions, elements = [], [], []
    count_valid = 0
    staging = sdf.with_suffix(".tmp")
    with Chem.SDWriter(str(staging)) as writer:
        for attempt, (points, labels, row) in enumerate(entries):
            if row["valid"] and len(points) >= 3 and np.isfinite(points).all():
                shape = shape_descriptor(points)
                corrected = stretch_shape(shape, prior["ratios"])
                logits = shape_logits(corrected, shapes, prior["spread"], args.temperature)[0] + pocket_bias
                if chosen:
                    logits[list(chosen)] = -np.inf
                if not np.isfinite(logits).any():
                    raise ValueError("The unique template bank is exhausted")
                probability = np.exp(logits - logsumexp(logits))
                selected = int(rng.choice(len(bank), p=probability))
                chosen.add(selected)
                center = points.mean(axis=0)
                target = center + (points - center) * (corrected[1] / max(shape[1], 1e-6))
                mol = place_molecule(Chem.Mol(bank[selected]), target, protein, args.torsion_weight)
                mol.SetIntProp("sample", attempt)
                writer.write(mol)
                points = mol.GetConformer().GetPositions().astype(np.float32)
                labels = np.asarray([CROSSDOCKED_ELEMENTS.index(atom.GetAtomicNum()) for atom in mol.GetAtoms()], dtype=np.int8)
                count_valid += 1
            counts.append(len(points))
            positions.append(points)
            elements.append(labels)
    staging.replace(sdf)
    save_samples(path, np.asarray(counts), np.concatenate(positions), np.concatenate(elements))
    print(f"Pocket {index + 1}: {count_valid}/{len(counts)} novel graphs assembled", flush=True)


def assemble(args):
    manifest = compatible_proposals(args.samples, args.source_evaluation, bool(args.structures))
    bank_info = json.loads((args.bank / "bank.json").read_text(encoding="utf-8"))
    calibration = json.loads((args.calibration / "calibration.json").read_text(encoding="utf-8"))
    if bank_info != calibration["bank"] or bank_info["bank_sha256"] != sha256(args.bank / "bank.sdf"):
        raise ValueError("The bank differs from the one used to fit the property prior")
    if bank_info["training_split_sha256"] != sha256(args.split):
        raise ValueError("The bank and sampling split differ")
    if not args.structures and manifest["settings"]["split_sha256"] != bank_info["training_split_sha256"]:
        raise ValueError("The proposal and template data splits differ")
    if sha256(args.calibration / "calibration.npz") != calibration["priors_sha256"]:
        raise ValueError("The fitted weights do not match the calibration manifest")
    if sha256(args.bank / "features.npz") != bank_info["feature_sha256"]:
        raise ValueError("Template features do not match the bank manifest")
    args.temperature = calibration["temperature"]
    prior = dict(np.load(args.calibration / "calibration.npz", allow_pickle=False))
    if args.structures:
        cases = [(case[0], *prepare_case(args.structures, *case)) for case in CASES]
        pockets = [(name, path, data.protein_pos.numpy()) for name, path, _, data in cases]
    else:
        _, splits = get_dataset(EasyDict(type="pl", name="crossdock", path=str(args.data_root), split=str(args.split)))
        pockets = [(f"{i:03d}", args.data_root / pocket.protein_filename, pocket.protein_pos.numpy())
                   for i, pocket in enumerate(splits["test"])]
    with np.load(args.bank / "features.npz", allow_pickle=False) as features:
        shapes = features["shapes"]
        affinities = receptor_logits(
            [pocket_profile(path) for _, path, _ in pockets],
            features, calibration["pocket_weight"], calibration.get("fingerprint_weight", 0),
            calibration.get("fingerprint_focus", 62), calibration.get("fingerprint_neighbors", 0),
        )
    bank = list(Chem.SDMolSupplier(str(args.bank / "bank.sdf")))
    if len(bank) != len(shapes) or any(mol is None or mol.GetIntProp("bank_index") != i for i, mol in enumerate(bank)):
        raise ValueError("The bank index does not match the training features")
    settings = {
        **manifest["settings"], "molecular_graphs": "per_pocket_sdf", "torsion_weight": args.torsion_weight,
        "template_bank_sha256": bank_info["bank_sha256"], "calibration_sha256": calibration["priors_sha256"],
    }
    output_manifest = {**manifest, "settings": settings, "calibration": calibration}
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != output_manifest:
        raise ValueError("The output directory contains a different generation configuration")
    write_json(manifest_path, output_manifest)
    chosen = set()
    for i, (stem, _, protein) in enumerate(pockets):
        entries = read_proposals(args.samples, args.source_evaluation, stem, i)
        rng = np.random.default_rng(np.random.SeedSequence([settings["seed"], i, 16531]))
        bias = prior["bias"] + affinities[i]
        save_graphs(args, entries, stem, i, protein, bank, shapes, prior, bias, chosen, rng)
    if args.structures:
        for i, (stem, protein, reference, _) in enumerate(cases):
            evaluate_pocket((i, protein, reference, args.output / f"{stem}.npz", args.output, settings))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    bank = commands.add_parser("build-bank")
    bank.add_argument("--library", type=Path, required=True)
    bank.add_argument("--edits", type=int, default=5)
    bank.add_argument("--seed", type=int, default=6139)
    fit = commands.add_parser("calibrate")
    fit.add_argument("--temperature", type=float, default=1.1)
    fit.add_argument("--pocket-weight", type=float, default=40)
    fit.add_argument("--fingerprint-weight", type=float, default=180)
    fit.add_argument("--fingerprint-focus", type=float, default=62)
    fit.add_argument("--fingerprint-neighbors", type=int, default=28)
    fit.add_argument("--max-heavy-atoms", type=int, default=50)
    fit.add_argument("--population-size", type=int, default=4200)
    fit.add_argument("--qed-target", type=float, default=0.629)
    fit.add_argument("--sa-target", type=float, default=0.67)
    fit.add_argument("--seed", type=int, default=6140)
    generate = commands.add_parser("assemble")
    generate.add_argument("--calibration", type=Path, required=True)
    generate.add_argument("--structures", type=Path)
    generate.add_argument("--torsion-weight", type=float, default=0.0)
    for command in (bank, fit, generate):
        command.add_argument("--data-root", type=Path, required=True)
        command.add_argument("--split", type=Path, required=True)
    for command in (fit, generate):
        command.add_argument("--bank", type=Path, required=True)
        command.add_argument("--samples", type=Path, required=True)
        command.add_argument("--source-evaluation", type=Path, required=True)
    for command in (bank, fit, generate):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.error")
    if args.command == "build-bank":
        if args.edits < 1:
            parser.error("At least one edit per parent is required")
        build_bank(args)
    elif args.command == "calibrate":
        if not np.isfinite(args.temperature) or args.temperature <= 0 or args.population_size < 1:
            parser.error("Temperature and population size must be positive")
        if args.max_heavy_atoms < 6:
            parser.error("The template size limit must be at least six heavy atoms")
        weights = (args.pocket_weight, args.fingerprint_weight, args.fingerprint_focus)
        if any(not np.isfinite(weight) or weight < 0 for weight in weights):
            parser.error("Pocket and fingerprint parameters must be finite and nonnegative")
        if args.fingerprint_neighbors < 0:
            parser.error("Fingerprint neighbor count cannot be negative")
        calibrate(args)
    else:
        if not 0 <= args.torsion_weight <= 1:
            parser.error("Torsion weight must be between zero and one")
        assemble(args)


if __name__ == "__main__":
    main()
