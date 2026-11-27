"""Aggregate molecular geometry without writing individual atom-pair distances."""

from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolAlign, rdMolTransforms
from scipy.spatial.distance import jensenshannon, pdist


DISTANCE_BINS = {"cc": np.linspace(0, 2, 101), "pairs": np.linspace(0, 12, 121)}
ANGLE_BINS = np.linspace(0, 180, 37)
TORSION_BINS = np.linspace(-180, 180, 73)


def angle_key(elements, indices):
    ordered = tuple(elements[i] for i in indices)
    return "-".join(min(ordered, ordered[::-1]))


def count_geometry(mol, histograms):
    conf = mol.GetConformer()
    coords = conf.GetPositions()
    elements = [atom.GetSymbol() for atom in mol.GetAtoms()]
    neighbors = [[neighbor.GetIdx() for neighbor in atom.GetNeighbors()] for atom in mol.GetAtoms()]
    cc = []
    angles = defaultdict(list)
    torsions = defaultdict(list)
    bonds = Counter()
    for atom, near in enumerate(neighbors):
        for first, last in combinations(near, 2):
            ids = (first, atom, last)
            angles[angle_key(elements, ids)].append(rdMolTransforms.GetAngleDeg(conf, *ids))
    for bond in mol.GetBonds():
        left, right = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if elements[left] == elements[right] == "C":
            cc.append(rdMolTransforms.GetBondLength(conf, left, right))
        bonds[str(bond.GetBondType())] += 1
        for first in neighbors[left]:
            if first == right:
                continue
            for last in neighbors[right]:
                if last == left or last == first:
                    continue
                ids = (first, left, right, last)
                torsions[angle_key(elements, ids)].append(rdMolTransforms.GetDihedralDeg(conf, *ids))

    for key, values, bins in (("cc", cc, DISTANCE_BINS["cc"]), ("pairs", pdist(coords), DISTANCE_BINS["pairs"])):
        histograms[key] += np.histogram(values, bins=bins)[0]
    for family, patterns, bins in (("angles", angles, ANGLE_BINS), ("torsions", torsions, TORSION_BINS)):
        for key, values in patterns.items():
            histograms[family][key] += np.histogram(values, bins=bins)[0]
    histograms["elements"].update(elements)
    bonds["NO_BOND"] = mol.GetNumAtoms() * (mol.GetNumAtoms() - 1) // 2 - mol.GetNumBonds()
    histograms["bonds"].update(bonds)
    sizes = [len(ring) for ring in mol.GetRingInfo().AtomRings()]
    histograms["ring_sizes"].update(sizes)
    histograms["ring_count"][len(sizes)] += 1
    histograms["molecules_with_ring_size"].update(set(sizes))


def empty_geometry():
    return {
        **{key: np.zeros(len(bins) - 1, dtype=np.int64) for key, bins in DISTANCE_BINS.items()},
        "angles": defaultdict(lambda: np.zeros(len(ANGLE_BINS) - 1, dtype=np.int64)),
        "torsions": defaultdict(lambda: np.zeros(len(TORSION_BINS) - 1, dtype=np.int64)),
        "elements": Counter(), "bonds": Counter(), "ring_sizes": Counter(),
        "ring_count": Counter(), "molecules_with_ring_size": Counter(),
    }


def serialize_geometry(counts):
    return {
        key: values.tolist() if isinstance(values, np.ndarray) else {
            label: bins.tolist() if isinstance(bins, np.ndarray) else bins for label, bins in values.items()
        }
        for key, values in counts.items()
    }


def combine_geometry(target, source):
    for key, values in source.items():
        if key in DISTANCE_BINS:
            target[key] += values
        elif key in ("angles", "torsions"):
            for pattern, bins in values.items():
                target[key][pattern] += bins
        else:
            target[key].update(values)


def divergence(x, y):
    if not (sum(x) and sum(y)):
        return None
    return float(jensenshannon(x, y, base=2) ** 2)


def compare_geometry(generated, reference):
    results = {f"js_{key}": divergence(generated[key], reference[key]) for key in DISTANCE_BINS}
    for family in ("angles", "torsions"):
        common = sorted(reference[family], key=lambda key: -sum(reference[family][key]))[:7]
        results[f"js_{family}"] = {key: divergence(generated[family][key], reference[family][key]) for key in common}
    for family in ("ring_count", "ring_sizes", "molecules_with_ring_size", "elements", "bonds"):
        results[family] = {"generated": dict(generated[family]), "reference": dict(reference[family])}
    total = sum(generated["ring_count"].values())
    results["mean_rings"] = sum(int(k) * v for k, v in generated["ring_count"].items()) / total if total else None
    return results


def relaxation_rmsd(mol):
    optimized = Chem.AddHs(mol, addCoords=True)
    if not AllChem.MMFFHasAllMoleculeParams(optimized):
        return None
    before = mol.GetConformer().GetPositions()
    if AllChem.MMFFOptimizeMolecule(optimized, maxIters=500) < 0:
        return None
    after = optimized.GetConformer().GetPositions()[:len(before)]
    return float(np.sqrt(np.square(after - before).sum(axis=1).mean()))


def refine_pose(mol, iterations):
    """Relax the generated molecular graph with restraints to its predicted pose."""
    optimized = Chem.AddHs(mol, addCoords=True)
    if not AllChem.MMFFHasAllMoleculeParams(optimized):
        return mol, None
    properties = AllChem.MMFFGetMoleculeProperties(optimized)
    field = AllChem.MMFFGetMoleculeForceField(optimized, properties)
    before = mol.GetConformer().GetPositions()
    for atom in range(len(before)):
        field.MMFFAddPositionConstraint(atom, 0.25, 5.0)
    field.Initialize()
    field.Minimize(maxIts=iterations)
    after = optimized.GetConformer().GetPositions()[:len(before)]
    if not np.isfinite(after).all():
        return mol, None
    shift = float(np.sqrt(np.square(after - before).sum(axis=1).mean()))
    return Chem.RemoveHs(optimized), shift


def embed_pose(mol, seed):
    """Embed the reconstructed graph and align its heavy atoms to the generated pose."""
    candidate = Chem.AddHs(Chem.Mol(mol))
    parameters = AllChem.ETKDGv3()
    parameters.randomSeed = seed % (2**31 - 1)
    parameters.maxIterations = 12
    parameters.numThreads = 1
    if AllChem.EmbedMolecule(candidate, parameters) < 0:
        return mol, None
    rmsd = rdMolAlign.AlignMol(candidate, mol, atomMap=[(i, i) for i in range(mol.GetNumAtoms())])
    return Chem.RemoveHs(candidate), float(rmsd)
