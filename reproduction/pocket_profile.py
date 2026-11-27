"""Rotation-invariant profiles of amino-acid pairs in a pocket."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import pdist

from utils.protein_ligand import PDBProtein


AMINO_ACIDS = {name: index for index, name in enumerate(sorted(PDBProtein.AA_NAME_NUMBER))}
DISTANCE_EDGES = np.arange(2.0, 20.1, 1.0)


def pocket_profile(path):
    points, residue_types = [], []
    residues = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("ATOM  ") or line[12:16].strip() != "CA" or line[16] not in " A":
            continue
        name, residue = line[17:20], line[21:27]
        if name not in AMINO_ACIDS or residue in residues:
            continue
        residues.add(residue)
        points.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
        residue_types.append(AMINO_ACIDS[name])
    aa_count = len(AMINO_ACIDS)
    count = len(DISTANCE_EDGES) + 1
    if len(points) < 2:
        return np.zeros(aa_count**2 * count, dtype=np.float32)
    types = np.asarray(residue_types)
    left, right = np.triu_indices(len(points), 1)
    groups = np.minimum(types[left], types[right]) * aa_count + np.maximum(types[left], types[right])
    bands = np.digitize(pdist(points), DISTANCE_EDGES)
    hist = np.bincount(groups * count + bands, minlength=aa_count**2 * count).reshape(-1, count)
    profile = np.sqrt(gaussian_filter1d(hist.astype(np.float32), sigma=0.65, axis=1)).ravel()
    return profile / np.linalg.norm(profile)
