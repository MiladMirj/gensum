#!/bin/bash
# Author: Milad Mirjalili - GVIS, University of León
# Project: GenSum - Unified Reproduction Study of Generative Video Summarizers
# Source this file before running Python on a GPU node if torch cannot find libcudart or libcublas:
# it puts the NVIDIA libraries bundled in the venv on LD_LIBRARY_PATH (usage: source scripts/cuda_env.sh [venv]).

gsb_cuda_env() {
    local venv="${1:-${VIRTUAL_ENV:-$PWD/.venv}}"
    local dir found=0

    for dir in "$venv"/lib/python3.*/site-packages/nvidia/*/lib \
               "$venv"/lib/python3.*/site-packages/nvidia/*/lib64 \
               "$venv"/lib64/python3.*/site-packages/nvidia/*/lib \
               "$venv"/lib64/python3.*/site-packages/nvidia/*/lib64; do
        [ -d "$dir" ] || continue
        case ":${LD_LIBRARY_PATH:-}:" in
            *":$dir:"*) ;;
            *) LD_LIBRARY_PATH="$dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; found=$((found + 1)) ;;
        esac
    done
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"

    if [ "$found" -eq 0 ]; then
        echo "[env] WARNING: no site-packages/nvidia/*/lib found under $venv."
        echo "[env] Either the venv is not built (run 'make'), or this torch wheel is CPU-only,"
        echo "[env] or the cluster expects a module (try: module load cuda) instead."
    else
        echo "[env] added $found NVIDIA library dir(s) from the venv to LD_LIBRARY_PATH"
    fi
    return 0
}

gsb_cuda_env
