#!/usr/bin/env bash
set -euo pipefail

python_bin=${PYTHON_BIN:-python3}
env_dir=${1:-.venv}
export PIP_DISABLE_PIP_VERSION_CHECK=1
export PIP_NO_CACHE_DIR=1

venv_flags=()
if [[ ${MGDM_USE_BASE_TORCH:-0} == 1 ]]; then
    venv_flags+=(--system-site-packages)
fi
"$python_bin" -m venv "${venv_flags[@]}" "$env_dir"
pip_install=("$env_dir/bin/python" -m pip install --progress-bar off)
if [[ ${MGDM_USE_BASE_TORCH:-0} == 1 ]]; then
    "$env_dir/bin/python" -c 'import torch; assert torch.__version__ == "2.12.1+cu130", torch.__version__'
    pyg_target=2.12.0+cu130
else
    "${pip_install[@]}" --index-url https://download.pytorch.org/whl/cu124 \
        torch==2.5.1+cu124 torchvision==0.20.1+cu124
    pyg_target=2.5.0+cu124
fi
"${pip_install[@]}" --no-index --no-deps --only-binary=:all: \
    --find-links "https://data.pyg.org/whl/torch-$pyg_target.html" \
    torch-scatter==2.1.2 torch-sparse==0.6.18
"${pip_install[@]}" \
    biopython==1.83 easydict==1.13 einops==0.8.0 lmdb==1.5.1 \
    matplotlib==3.9.2 numpy==1.26.4 openbabel-wheel==3.1.1.22 \
    PyYAML==6.0.2 rdkit==2023.9.6 scipy==1.13.1 tensorboard==2.20.0 \
    torch-geometric==2.6.1 tqdm==4.66.5 vina==1.2.7
if [[ ${MGDM_USE_BASE_TORCH:-0} == 1 ]]; then
    "${pip_install[@]}" ninja==1.11.1.3
    export PATH="$env_dir/bin:$PATH"
    CUDA_HOME=${CUDA_HOME:-/usr/local/cuda} FORCE_CUDA=1 \
        TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-8.9} MAX_JOBS=${MAX_JOBS:-8} \
        "${pip_install[@]}" --no-build-isolation --no-deps torch-cluster==1.6.3
else
    "${pip_install[@]}" --no-index --no-deps --only-binary=:all: \
        --find-links "https://data.pyg.org/whl/torch-$pyg_target.html" torch-cluster==1.6.3
fi

"$env_dir/bin/python" -c 'import torch, torch_geometric, torch_cluster, torch_scatter, torch_sparse; from openbabel import openbabel; from rdkit import Chem; print(torch.__version__, torch_geometric.__version__, torch.cuda.get_device_name())'
