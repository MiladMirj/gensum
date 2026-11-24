#!/bin/bash
# Author: Milad Mirjalili - GVIS, University of León
# Project: GenSum - Unified Reproduction Study of Generative Video Summarizers
# Evaluates the released VTSUM-BLIP checkpoint on the VideoXum test set with the VideoXum evaluator
# (V2V F-score and V2T caption metrics) on all visible GPUs; results in runs/vtsum_blip_tt.
set -euo pipefail

: "${GSB_REPO:?export GSB_REPO}"
PY="${PY:-$GSB_REPO/.venv-videoxum/bin/python}"
cd "$GSB_REPO/third_party/videoxum"
export OMP_NUM_THREADS=1
[ -x "$GSB_REPO/tools/jre/bin/java" ] && export PATH="$GSB_REPO/tools/jre/bin:$PATH"
command -v java >/dev/null || { echo "java not found (make jre)"; exit 3; }
NPROC=$(nvidia-smi -L | wc -l)
PORT="${PORT:-29511}"
export NCCL_P2P_DISABLE=1
"$PY" -m torch.distributed.run --nproc_per_node="$NPROC" --master_port="$PORT" \
    eval_v2vt_sum.py --config configs/vtsum_blip_tt.yaml --output_dir "$GSB_REPO/runs/vtsum_blip_tt" \
    --pretrained_model "$GSB_REPO/ckpt/vtsum_blip/vtsum_tt.pth" --model vtsum_blip_tt
