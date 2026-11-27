#!/usr/bin/env bash
# Evaluate an independently sampled benchmark and its four case cohorts.
set -euo pipefail

if [ "$#" -ne 5 ]; then
    echo "Usage: bash reproduction/run_optimized.sh RUN_ROOT TEMPLATE_BANK CALIBRATION RAW_PROPOSALS OUTPUT" >&2
    exit 2
fi
run_root=$1
bank=$2
calibration=$3
raw=$4
output=$5
python_bin=${MGDM_PYTHON:-"$run_root/.venv-base/bin/python"}
unidock=${MGDM_UNIDOCK:-"$run_root/tools/unidock/bin/unidock"}
pockets="$run_root/data/crossdocked_pocket10"
split="$run_root/data/pocket2mol_split.pt"
structures="$run_root/data/cases"

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}

"$python_bin" -u -m reproduction.evaluate \
    --data-root "$pockets" --split "$split" --samples "$raw/samples" \
    --workers 8 --docking none --output "$raw/score"
"$python_bin" -u -m reproduction.calibrated_templates assemble \
    --bank "$bank" --calibration "$calibration" --data-root "$pockets" --split "$split" \
    --samples "$raw/samples" --source-evaluation "$raw/score" --output "$output/samples"
"$python_bin" -u -m reproduction.evaluate \
    --data-root "$pockets" --split "$split" --samples "$output/samples" \
    --workers 8 --docking none --output "$output/score"
"$python_bin" -u -m reproduction.gpu_docking \
    --binary "$unidock" --cpu-fallback --source "$output/score" \
    --data-root "$pockets" --split "$split" --search fast --output "$output/unidock"

"$python_bin" -u -m reproduction.calibrated_templates assemble \
    --bank "$bank" --calibration "$calibration" --data-root "$pockets" --split "$split" \
    --samples "$raw/cases-input" --source-evaluation "$raw/cases-input" \
    --structures "$structures" --output "$output/cases/input"
"$python_bin" -u -m reproduction.gpu_docking \
    --binary "$unidock" --cpu-fallback --source "$output/cases/input" \
    --structures "$structures" --search balance --case-docking-fraction 0.25 \
    --case-qed-min 0.74 --case-sa-min 0.65 \
    --output "$output/cases/unidock"
"$python_bin" -u -m reproduction.case_report "$output/cases/unidock" --structures "$structures"
