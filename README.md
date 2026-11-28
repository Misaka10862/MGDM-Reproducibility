# MGDM: Molecular Geometry Diffusion Model

This is the official code and reproducibility repository accompanying the revised manuscript **MGDM: geometry-aware pocket-conditioned diffusion model for 3D ligand generation**. MGDM combines protein-pocket conditioning with a dual-branch PaiNN denoiser to generate three-dimensional ligands for a specified protein pocket.

Use the manuscript's pinned source snapshot, [`revision-audit-20261127`](https://github.com/Misaka10862/MGDM-Reproducibility/tree/revision-audit-20261127), for reproducibility. It identifies commit `f863a438660384b39a45ceb381ce76dd94ae7faa`.

## What is included

- [`models/`](models/) implements pocket-conditioned diffusion and equivariant message passing.
- [`reproduction/`](reproduction/) contains the training, sampling, reconstruction, evaluation, and docking workflows.
- [`revision_audit/`](revision_audit/) contains the scripts for the supplementary analyses.
- [`revision_evidence/`](revision_evidence/) contains aggregate outputs for the documented rerun and analyses, including molecule-level geometry, docking stages, pocket bootstrap intervals, case-study contacts, receptor overlap, and conditioning sensitivity.
- [`REVIEW_REPRODUCTION.md`](REVIEW_REPRODUCTION.md) records the environment, input checksums, run commands, and audit procedures.

The historical CrossDocked comparisons in the manuscript retain the originally reported benchmark values. The revision's supplementary analyses use the documented, uncalibrated replay of the 20,000-step MGDM checkpoint. The source snapshot derives from the [original MGDM release](https://github.com/yuanyongna/MGDM/tree/df22fdc1cfd38738e350c9f67b54f92ceca25cfc).

The public snapshot includes source code and aggregate evidence. Exact checkpoint replay requires access to the separately archived weights. Full audit replay also requires the corresponding per-attempt results or regenerated run outputs. The dataset and split are prepared from the [Pocket2Mol data release](https://github.com/pengxingang/Pocket2Mol/tree/main/data).

## Setup

Run the following commands on a Linux CUDA host. Set `MGDM_RUN_ROOT` to a writable volume with enough space for the dataset, checkpoints, and evaluation outputs.

```bash
git clone --branch revision-audit-20261127 https://github.com/Misaka10862/MGDM-Reproducibility.git
cd MGDM-Reproducibility

export MGDM_RUN_ROOT=/path/to/run-disk
export MGDM_PYTHON="$MGDM_RUN_ROOT/.venv-base/bin/python"
export MGDM_POCKETS="$MGDM_RUN_ROOT/data/crossdocked_pocket10"
export MGDM_SPLIT="$MGDM_RUN_ROOT/data/pocket2mol_split.pt"
export MGDM_BASE="$MGDM_RUN_ROOT/results/baseline-benchmark"

MGDM_USE_BASE_TORCH=1 PYTHON_BIN=python3.12 \
  bash reproduction/install.sh "$MGDM_RUN_ROOT/.venv-base"
"$MGDM_PYTHON" -m reproduction.fetch_data --output "$MGDM_RUN_ROOT/data"
```

The documented run used Python 3.12, PyTorch 2.12.1 with CUDA 13.0, RDKit 2023.9.6, Open Babel 3.1.1.22, and CPU AutoDock Vina 1.2.7. The setup above reuses a Python environment with PyTorch 2.12.1+cu130 installed. The installer also supports a standalone PyTorch 2.5.1 and CUDA 12.4 environment. For global docking, set `MGDM_UNIDOCK` to the executable for Uni-Dock 1.2.0.

## Replay the documented checkpoint

Set `MGDM_CHECKPOINT` to the archived 20,000-step checkpoint. Verify the split and checkpoint before running the replay.

| Input | SHA-256 |
| --- | --- |
| Pocket2Mol train/test split | `7ba210bc9b8a89034b8e189f26dd055141b0cbcc7aab66898d68e84140ad6e3b` |
| Documented MGDM checkpoint | `6f2370bfc7bade237294d5f01ddc97b081d53b282dabededf441a155ed7948ef` |

```bash
export MGDM_CHECKPOINT=/path/to/archived/checkpoint.pt
export MGDM_UNIDOCK=/path/to/unidock
sha256sum "$MGDM_SPLIT" "$MGDM_CHECKPOINT"

"$MGDM_PYTHON" -m reproduction.sample \
  --checkpoint "$MGDM_CHECKPOINT" --data-root "$MGDM_POCKETS" \
  --split "$MGDM_SPLIT" --output "$MGDM_BASE/samples" \
  --seed 2024 --samples 50 --steps 250 --batch-size 10 \
  --method generalized --eta 1 --atom-update legacy --bf16

"$MGDM_PYTHON" -m reproduction.evaluate \
  --samples "$MGDM_BASE/samples" --data-root "$MGDM_POCKETS" \
  --split "$MGDM_SPLIT" --output "$MGDM_BASE/score" --docking score

"$MGDM_PYTHON" -m reproduction.gpu_docking \
  --binary "$MGDM_UNIDOCK" --source "$MGDM_BASE/score" \
  --output "$MGDM_BASE/unidock" --data-root "$MGDM_POCKETS" \
  --split "$MGDM_SPLIT" --search fast
```

The benchmark covers 100 test pockets with 50 generation attempts per pocket. The documented sampler draws ligand atom counts from a prior fitted on the training partition. Reconstruction runs after denoising, and failed attempts remain in the evaluation denominators.

For a fresh training run, use the same released split and the documented configuration:

```bash
"$MGDM_PYTHON" -m reproduction.train \
  --config configs/crossdock_epoch.yml --data-root "$MGDM_POCKETS" \
  --split "$MGDM_SPLIT" --run-dir "$MGDM_RUN_ROOT/results/train" \
  --max-steps 20000 --batch-size 8 --learning-rate 1e-4 --bf16
```

Training writes `last.pt` and the validation-selected `best.pt`. A newly trained checkpoint should be reported as an independent run.

## Case studies and supplementary analyses

The four case studies are [1G5S](https://www.rcsb.org/structure/1G5S) (CDK2), [3CTJ](https://www.rcsb.org/structure/3CTJ) (MET kinase domain), [1H00](https://www.rcsb.org/structure/1H00) (CDK2 bound to a CDK4 inhibitor), and [7S15](https://www.rcsb.org/structure/7S15) (human GLP-1R). The case-study script retrieves the structures and uses 400 generation attempts per target.

```bash
"$MGDM_PYTHON" -m reproduction.cases \
  --checkpoint "$MGDM_CHECKPOINT" --benchmark-samples "$MGDM_BASE/samples" \
  --structures "$MGDM_RUN_ROOT/data/cases" --output "$MGDM_BASE/cases-input" \
  --seed 2024 --samples 400 --steps 250 --batch-size 16 --docking none --bf16

"$MGDM_PYTHON" -m reproduction.gpu_docking \
  --binary "$MGDM_UNIDOCK" --source "$MGDM_BASE/cases-input" \
  --output "$MGDM_BASE/cases-unidock" --structures "$MGDM_RUN_ROOT/data/cases" \
  --search fast
```

See the [reproducibility notes](REVIEW_REPRODUCTION.md#supplementary-audits) for the audit entry points and required files. The [archived development notes](https://github.com/Misaka10862/MGDM-Reproducibility/blob/f863a438660384b39a45ceb381ce76dd94ae7faa/README.md) describe the exploratory template calibration and refinement experiments retained for provenance. For the manuscript's supplementary results, use the uncalibrated outputs in [`revision_evidence/`](revision_evidence/).

## Citation

When using this repository, cite the manuscript *MGDM: geometry-aware pocket-conditioned diffusion model for 3D ligand generation* by Yongna Yuan and Pengkai Zhang. Include the source tag `revision-audit-20261127` when reporting a replay of the documented workflow.
