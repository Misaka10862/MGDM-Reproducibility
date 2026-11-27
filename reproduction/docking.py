"""Reconstruct the benchmark's Vina scoring path from the available pocket files."""

import argparse
from pathlib import Path

import numpy as np
from openbabel import openbabel as ob
from rdkit import Chem
from vina import Vina


def receptor_pdbqt(protein_path, output):
    conversion = ob.OBConversion()
    conversion.SetInAndOutFormats("pdb", "pdbqt")
    conversion.AddOption("r", conversion.OUTOPTIONS)
    conversion.AddOption("c", conversion.OUTOPTIONS)
    protein = ob.OBMol()
    if not conversion.ReadFile(protein, str(protein_path)):
        raise ValueError(f"Could not read receptor {protein_path}")
    protein.AddHydrogens(False, True, 7.4)
    if not conversion.WriteFile(protein, str(output)):
        raise ValueError(f"Could not prepare receptor {output}")
    conversion.CloseOutFile()


def ligand_pdbqt(ligand):
    conversion = ob.OBConversion()
    conversion.SetInAndOutFormats("sdf", "pdbqt")
    molecule = ob.OBMol()
    mol_block = Chem.MolToMolBlock(Chem.AddHs(ligand, addCoords=True))
    if not conversion.ReadString(molecule, mol_block):
        raise ValueError("Open Babel could not prepare ligand PDBQT")
    charge_model = ob.OBChargeModel.FindType("gasteiger")
    if charge_model is not None:
        charge_model.ComputeCharges(molecule)
    return conversion.WriteString(molecule)


def grid_box(reference):
    coords = reference.GetConformer().GetPositions()
    center = coords.mean(axis=0)
    return center, np.maximum(20, 2 * np.abs(coords - center).max(axis=0) + 8)


class PocketDocking:
    def __init__(self, protein_path, reference, output, seed, exhaustiveness, cpus=1):
        self.exhaustiveness = exhaustiveness
        output = Path(output)
        receptor_pdbqt(protein_path, output)
        # The released code depends on unavailable precomputed PDBQT files.
        # Center the evaluation grid on the crystallographic ligand.
        center, size = grid_box(reference)
        self.vina = Vina(sf_name="vina", cpu=cpus, seed=seed, verbosity=0)
        self.vina.set_receptor(str(output))
        self.vina.compute_vina_maps(center=center.tolist(), box_size=size.tolist())

    def dock(self, ligand, mode):
        self.vina.set_ligand_from_string(ligand_pdbqt(ligand))
        if mode == "score":
            return float(self.vina.score()[0]), None
        if mode == "minimize":
            return float(self.vina.optimize()[0]), None
        self.vina.dock(exhaustiveness=self.exhaustiveness, n_poses=1)
        return float(self.vina.energies(n_poses=1)[0, 0]), self.vina.poses(n_poses=1)


def main():
    parser = argparse.ArgumentParser(description="Run CPU AutoDock Vina on prepared PDBQT input.")
    parser.add_argument("--receptor", required=True)
    parser.add_argument("--ligand", required=True)
    parser.add_argument("--center", type=float, nargs=3, required=True)
    parser.add_argument("--size", type=float, nargs=3, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--exhaustiveness", type=int, required=True)
    parser.add_argument("--cpus", type=int, required=True)
    args = parser.parse_args()
    vina = Vina(sf_name="vina", cpu=args.cpus, seed=args.seed, verbosity=0)
    vina.set_receptor(args.receptor)
    vina.set_ligand_from_file(args.ligand)
    vina.compute_vina_maps(center=args.center, box_size=args.size)
    vina.dock(exhaustiveness=args.exhaustiveness, n_poses=1)
    print(vina.poses(n_poses=1), end="")


if __name__ == "__main__":
    main()
