"""Trace message edges and target masks for a fixed legacy MGDM checkpoint."""
import json
from pathlib import Path

import torch

from reproduction.sample import load_model
from utils.datasets import get_dataset
from utils.transforms import CountNodesPerGraph, FeaturizeLigandAtom, FeaturizeProteinAtom, GetAdj


def main():
    torch.set_num_threads(1)
    torch.manual_seed(2024)
    model, config, step = load_model(Path("results/train-resumed/best.pt"), "cpu")
    config.dataset.path = str(Path("data/crossdocked_pocket10").resolve())
    config.dataset.split = str(Path("data/pocket2mol_split.pt").resolve())
    _, subsets = get_dataset(config.dataset)
    results = []

    def record_edges(branch):
        def hook(_module, _args, kwargs):
            captured[branch] = kwargs["edge_index"].detach().clone()
        return hook

    with torch.inference_mode():
        for index in (0, 1, 10, 100, 1000, 5000, 10000, 20000):
            data = subsets["train"][index]
            covalent = data.ligand_bond_index.size(1)
            data = GetAdj(protein_edges=False)(CountNodesPerGraph()(
                FeaturizeLigandAtom(pocket=True)(FeaturizeProteinAtom(pocket=True)(data))))
            n_ligand, n_protein = len(data.ligand_pos), len(data.protein_pos)
            ligand_batch = torch.zeros(n_ligand, dtype=torch.long)
            protein_batch = torch.zeros(n_protein, dtype=torch.long)
            timestep = torch.tensor([500])
            xyz = data.ligand_pos + 0.2 * torch.randn_like(data.ligand_pos)
            emb = model.protein_encoder(node_attr=data.protein_atom_feature_full.float(),
                                        pos=data.protein_pos, batch=protein_batch)
            kwargs = dict(ligand_atom_type=data.ligand_atom_feature.float(),
                          ligand_pos=xyz, ligand_batch=ligand_batch, protein_embeddings=emb,
                          protein_atom_feature=data.protein_atom_feature.float(), protein_pos=data.protein_pos,
                          protein_backbone_mask=data.protein_is_backbone, protein_batch=protein_batch,
                          time_step=timestep)
            captured = {}
            hooks = [model.encoder_local.register_forward_pre_hook(record_edges("short"), with_kwargs=True),
                     model.encoder_global.register_forward_pre_hook(record_edges("long"), with_kwargs=True)]
            try:
                out = model.net(**kwargs, return_edges=True, ligand_bond_index=data.ligand_bond_index,
                                ligand_bond_type=data.ligand_bond_type)
                training_message = dict(captured)
                predicted = model.net(**kwargs, return_edges=False, ligand_bond_index=torch.empty((2, 0), dtype=torch.long),
                                      ligand_bond_type=torch.empty(0, dtype=torch.long))
            finally:
                for hook in hooks:
                    hook.remove()
            assert all(torch.equal(captured[key], edges) for key, edges in training_message.items())
            for first, second in zip(out[:4], predicted, strict=True):
                torch.testing.assert_close(first, second)
            aux_dist, local_mask = out[-2][:, 0], out[-1]
            global_mask = (~local_mask) & (aux_dist > model.config.cutoff) & (aux_dist <= model.config.g_cutoff)
            results.append(dict(index=index, ligand_nodes=n_ligand, sdf_covalent_directed_edges=covalent,
                                auxiliary_directed_edges=out[-4].size(1), local_targets=int(local_mask.sum()),
                                global_targets=int(global_mask.sum()),
                                message_edges={name: dict(total=edges.size(1),
                                    protein_protein=int((edges >= n_ligand).all(dim=0).sum()))
                                    for name, edges in captured.items()}))
    out = Path("results/revision-audit/graph-trace.json")
    out.write_text(json.dumps(dict(checkpoint_step=step, graph_and_predictions_match=True, records=results), indent=2) + "\n")


if __name__ == "__main__":
    main()
