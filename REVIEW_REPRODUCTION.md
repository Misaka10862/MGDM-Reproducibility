# MGDM revision reproducibility

This source snapshot starts from the repaired implementation derived from
[the original MGDM release](https://github.com/yuanyongna/MGDM) at
df22fdc1cfd38738e350c9f67b54f92ceca25cfc. The original publication table values
and their provenance are distinct from the documented runs below.

| Item | SHA-256 |
| --- | --- |
| Released Pocket2Mol test/train split | 7ba210bc9b8a89034b8e189f26dd055141b0cbcc7aab66898d68e84140ad6e3b |
| Documented step-20,000 checkpoint | 6f2370bfc7bade237294d5f01ddc97b081d53b282dabededf441a155ed7948ef |
| Uni-Dock 1.2.0 binary | 08eef4d420f0923f61c6a8ed8194009e618275d00ce62a53b15bf2b07f2b4a6b |
| Optimized-run summary | 6073bb40979ae8f896a353a4659da873f71aef903eaa13fdbb1a41e876653b03 |

The snapshot includes scripts and aggregate outputs. The dataset, fitted
checkpoints, multi-seed samples, poses and per-attempt result logs stay on the
cloud data disk. The released dataset recipe is in the original
[Pocket2Mol data README](https://github.com/pengxingang/Pocket2Mol/tree/main/data).

## Documented MGDM run

Use a Linux CUDA environment. The documented run used Python 3.12, PyTorch
2.12.1, CUDA 13.0, RDKit 2023.9.6, Open Babel wheel 3.1.1.22 and CPU Vina 1.2.7.
The bundled install script also describes a CUDA 12.4 path. Fresh training
and replaying the pinned checkpoint are separate reproducibility checks.
Use the checksum above before treating a local checkpoint as the archived
20,000-step weight. Setup and full rerun commands are in README.md. Use a
persistent run disk and set these paths in the same terminal session.

~~~sh
export MGDM_SRC=/path/to/source/checkout
export MGDM_RUN_ROOT=/path/to/run-disk
export MGDM_PYTHON="$MGDM_RUN_ROOT/.venv-base/bin/python"
export MGDM_POCKETS="$MGDM_RUN_ROOT/data/crossdocked_pocket10"
export MGDM_SPLIT="$MGDM_RUN_ROOT/data/pocket2mol_split.pt"
export MGDM_CHECKPOINT="$MGDM_RUN_ROOT/results/train-resumed/best.pt"
export MGDM_UNIDOCK="$MGDM_RUN_ROOT/tools/unidock/bin/unidock"
export MGDM_BASE="$MGDM_RUN_ROOT/results/baseline-benchmark"
cd "$MGDM_SRC"
"$MGDM_PYTHON" -m reproduction.fetch_data --output "$MGDM_RUN_ROOT/data"
"$MGDM_PYTHON" -m reproduction.train \
  --data-root "$MGDM_POCKETS" --split "$MGDM_SPLIT" \
  --run-dir "$MGDM_RUN_ROOT/results/train-resumed" \
  --max-steps 20000 --batch-size 8 --learning-rate 1e-4 --bf16
"$MGDM_PYTHON" -m reproduction.sample \
  --checkpoint "$MGDM_CHECKPOINT" --data-root "$MGDM_POCKETS" --split "$MGDM_SPLIT" \
  --output "$MGDM_BASE/samples" --seed 2024 --samples 50 --steps 250 \
  --batch-size 10 --method generalized --eta 1 --atom-update legacy --bf16
"$MGDM_PYTHON" -m reproduction.evaluate \
  --samples "$MGDM_BASE/samples" --data-root "$MGDM_POCKETS" --split "$MGDM_SPLIT" \
  --output "$MGDM_BASE/score" --docking score
"$MGDM_PYTHON" -m reproduction.gpu_docking \
  --binary "$MGDM_UNIDOCK" --source "$MGDM_BASE/score" --output "$MGDM_BASE/unidock" \
  --data-root "$MGDM_POCKETS" --split "$MGDM_SPLIT" --search fast
"$MGDM_PYTHON" -m reproduction.cases \
  --checkpoint "$MGDM_CHECKPOINT" --benchmark-samples "$MGDM_BASE/samples" \
  --structures "$MGDM_RUN_ROOT/data/cases" --output "$MGDM_BASE/cases-input" \
  --seed 2024 --samples 400 --steps 250 --batch-size 16 --bf16 --docking none
"$MGDM_PYTHON" -m reproduction.gpu_docking \
  --binary "$MGDM_UNIDOCK" --source "$MGDM_BASE/cases-input" \
  --output "$MGDM_BASE/cases-unidock" --structures "$MGDM_RUN_ROOT/data/cases" --search fast
~~~

The documented sampler fits the atom-count prior on the training partition.
Reconstruction is performed after denoising. The message graphs are radii
of 3 and 6 angstroms. The legacy distance-target constructor uses a separate
training adjacency. See the graph trace for direct comparison of the two
forward styles. Full benchmark evaluation is 100 pockets and 50 attempts
per pocket. Each case has 400 attempts. Failures remain in the attempt
denominators. Some legacy root-level entry points have other size protocols.

## Supplementary audits

Run the scripts from the run disk so that data/ and results/ resolve to the
paths generated above. Keep the released split order. Use the original
pre-docking SDFs from baseline-benchmark/score, and the separately archived
global redocking outputs from baseline-benchmark/unidock. The script
descriptive also reads the three raw seed directories and the three
verified-fp520 directories described in README.md. Those inputs can be
regenerated through the raw-sampling and template-assembly paths there.
For the raw repeats, place the uncalibrated evaluation using --docking none
under results/optimization/proposals/<seed>/score.

~~~sh
cd "$MGDM_RUN_ROOT"
export PYTHONPATH="$MGDM_SRC"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p results/revision-audit
"$MGDM_PYTHON" "$MGDM_SRC/revision_audit/revision_audit.py" descriptive
"$MGDM_PYTHON" "$MGDM_SRC/revision_audit/revision_audit.py" docking --workers 6
"$MGDM_PYTHON" "$MGDM_SRC/revision_audit/revision_graph.py"
"$MGDM_PYTHON" "$MGDM_SRC/revision_audit/revision_overlap.py"
"$MGDM_PYTHON" "$MGDM_SRC/revision_audit/revision_sensitivity.py"
"$MGDM_PYTHON" -m pip install --target results/revision-audit/pb-env \
  posebusters==0.6.5 rdkit==2024.9.6 numpy==1.26.4 pandas==2.2.3
PYTHONPATH="$PWD/results/revision-audit/pb-env:$MGDM_SRC" \
  "$MGDM_PYTHON" "$MGDM_SRC/revision_audit/revision_audit.py" geometry --workers 8
~~~

The archived geometry run used PoseBusters' molecule preset with the
energy-ratio module removed. Its separate MMFF94 relaxation summaries
use only converged minimizations. Docking uses Vina 1.2.7 for in situ and
local minimization and Uni-Dock 1.2.0 for the archived global results. The
reference redocking check uses CPU Vina with exhaustiveness 8. The
pocket-bootstrap RNG seed is 271828. The receptor audit queries public
PDBe/SIFTS mappings, which can change as structures are added. The
recorded intersections for the actual split are included under
revision_evidence/. The perturbation test uses matched-noise frozen
inference on the fixed, evenly spaced subset of 20 test pockets.

## Calibration scope

The three verified-fp520 draws use the same checkpoint and same set of test
pockets. A downstream template-assembly stage changes the molecular graph.
The template library is built with training ligands. The calibration fit
uses the development run's proposals on the benchmark test pockets,
published TPSA and LogP moments and mean ring count, training-geometry
histograms, and preset QED/SA targets. Case-selection settings were also
adjusted during development. The three seeds estimate repeatability of this
configured workflow. The evidence directory retains the calibration record,
the uncalibrated aggregate results, and the calibrated aggregates.
