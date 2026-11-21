#!/usr/bin/env bash
set -euo pipefail
GS_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
GS_WORKSPACE="$(dirname -- "$GS_ROOT")"
if [[ -n "${GS_NAV_PYTHON:-}" ]];then GS_PYTHON="$GS_NAV_PYTHON"
elif [[ -x "$GS_ROOT/.venv/bin/python" ]];then GS_PYTHON="$GS_ROOT/.venv/bin/python"
else GS_PYTHON=python3;fi
GS_DEPS="$(realpath -m -- "$GS_ROOT/.deps")"
export PYTHONPATH="$GS_DEPS:$GS_WORKSPACE${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export MAX_JOBS="${MAX_JOBS:-1}"
if [[ -z "${TORCH_CUDA_ARCH_LIST:-}" ]] && command -v nvidia-smi >/dev/null;then
 GS_GPU_ARCH="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | sort -u | paste -sd ';' -)" || GS_GPU_ARCH=''
 GS_ARCH_PATTERN='^[0-9]+[.][0-9]+(;[0-9]+[.][0-9]+)*$'
 if [[ "$GS_GPU_ARCH" =~ $GS_ARCH_PATTERN ]];then export TORCH_CUDA_ARCH_LIST="$GS_GPU_ARCH";fi
fi
if [[ -n "${GS_NAV_CUDA_HOME:-}" ]];then export CUDA_HOME="$(realpath -m -- "$GS_NAV_CUDA_HOME")"
elif [[ -x "$GS_ROOT/.cuda/bin/nvcc" ]];then export CUDA_HOME="$(realpath -m -- "$GS_ROOT/.cuda")";fi
export PATH="$GS_DEPS/bin:${CUDA_HOME:-/usr/local/cuda}/bin:$PATH"
export TORCH_EXTENSIONS_DIR="$(realpath -m -- "$GS_ROOT/.torch_extensions")"
exec "$GS_PYTHON" "$@"
