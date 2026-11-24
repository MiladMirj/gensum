#!/bin/bash
# Author: Milad Mirjalili - GVIS, University of León
# Project: GenSum - Unified Reproduction Study of Generative Video Summarizers
# Trains LLMVS on the five canonical splits (cap) or on the 20% validation carve-out (val20), captures every
# epoch, and exports the last-epoch and test-selected scores to preds/llmvs_<mode>[_besttest]/<dataset>/seed<seed>.
set -euo pipefail

MODE="$1"; DS="$2"; SEED="$3"
: "${GSB_DATA_ROOT:?export GSB_DATA_ROOT}"; : "${GSB_REPO:?export GSB_REPO}"
PY="${PY:-$GSB_REPO/.venv-llmvs/bin/python}"
if [ "$DS" = summe ]; then LR=0.000119; else LR=0.00007; fi
MODEL="${DS}_head2_layer3"; EMB="llama_emb/${DS}_sum/"
RUNS=runs; PREDS=preds; KS="0 1 2 3 4"; EPOCHS=200
[ "${GSB_SMOKE:-0}" = 1 ] && { RUNS=runs_smoke; PREDS=preds_smoke; KS="0"; EPOCHS=2; }
RUN="$GSB_REPO/$RUNS/llmvs_$MODE/$DS/seed$SEED"; mkdir -p "$RUN/besttest"
export GSB_CAPTURE="$RUN/capture"
if [ "$MODE" = val20 ]; then export GSB_LLMVS_SPLITS="$GSB_REPO/configs/splits/${DS}_val20_traintest_splits.json"; fi

cd "$GSB_REPO/third_party/LLMVS"
for K in $KS; do
  TAG="${DS}_split${K}_seed${SEED}_${MODE}"; [ "${GSB_SMOKE:-0}" = 1 ] && TAG="${TAG}_smoke"
  CK="Summaries/$MODEL/$DS/$TAG/best_rho_model"
  if [ ! -f "$CK/.gsb_done" ] || [ "${GSB_SMOKE:-0}" = 1 ]; then
    rm -rf "Summaries/$MODEL/$DS/$TAG" "$GSB_CAPTURE/split$K"
    GSB_SEED="$SEED" GSB_GPUS=1 "$PY" train.py \
        --tag "$TAG" --model "$MODEL" --lr "$LR" --epochs "$EPOCHS" --dataset "$DS" --reduced_dim 2048 \
        --num_heads 2 --num_layers 3 --split_idx "$K" --pt_path "$EMB"
    touch "$CK/.gsb_done"
  fi
  "$PY" gsb_dump_scores.py --dataset "$DS" --split_idx "$K" --ckpt "$CK/last.ckpt" --out "$RUN/split$K.json" --pt_path "$EMB"
  BEST=$(ls "$CK"/epoch=*.ckpt | head -1)
  "$PY" gsb_dump_scores.py --dataset "$DS" --split_idx "$K" --ckpt "$BEST" --out "$RUN/besttest/split$K.json" --pt_path "$EMB"
done

cd "$GSB_REPO"
SPL="configs/splits/${DS}_splits.json"; [ "${GSB_SMOKE:-0}" = 1 ] && SPL="configs/splits/smoke/${DS}_splits.json"
if [ "$DS" = tvsum ]; then H5="$GSB_DATA_ROOT/tvsum/data/eccv16_dataset_tvsum_google_pool5.h5"
else H5="$GSB_DATA_ROOT/sumMe/eccv16_dataset_summe_google_pool5.h5"; fi
for sub in "" besttest; do
  tag="llmvs_$MODE"; [ -n "$sub" ] && tag="llmvs_${MODE}_besttest"
  .venv/bin/python eval/export_scores.py --format generic_json --src "$RUN/$sub" --out "$PREDS/$tag/$DS/seed$SEED" \
      --splits "$SPL" --check_h5 "$H5"
done
