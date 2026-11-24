#!/bin/bash
# Author: Milad Mirjalili - GVIS, University of León
# Project: GenSum - Unified Reproduction Study of Generative Video Summarizers
# Trains and tests one method on one dataset for one seed over the five canonical splits,
# then exports the test scores to preds/<method>/<dataset>/seed<seed>/split{K}.json.
set -euo pipefail

METHOD="$1"; DS="$2"; SEED="$3"
: "${GSB_DATA_ROOT:?export GSB_DATA_ROOT}"; : "${GSB_REPO:?export GSB_REPO}"
TP="$GSB_REPO/third_party"
PY="${PY:-$GSB_REPO/.venv/bin/python}"
SPLITS="$GSB_REPO/configs/splits/${DS}_splits.json"
VAL_SPLITS="$GSB_REPO/configs/splits/${DS}_val_splits.json"
if [ "$DS" = tvsum ]; then
  H5="$GSB_DATA_ROOT/tvsum/data/eccv16_dataset_tvsum_google_pool5.h5"; ANNO="$GSB_DATA_ROOT/tvsum/data/ydata-tvsum50-anno.tsv"
  DSNAME=TVSum; MODE=tvsum
else
  H5="$GSB_DATA_ROOT/sumMe/eccv16_dataset_summe_google_pool5.h5"; ANNO=""
  DSNAME=SumMe; MODE=summe
fi
RUN="$GSB_REPO/runs/$METHOD/$DS/seed$SEED"
OUT="$GSB_REPO/preds/$METHOD/$DS/seed$SEED"
KS="0 1 2 3 4"
PREDS_ROOT="$GSB_REPO/preds"
E_DRDSN=(); E_GAN=(); E_SD=(); E_DDPM=()
if [ "${GSB_SMOKE:-0}" = 1 ]; then
  SPLITS="$GSB_REPO/configs/splits/smoke/${DS}_splits.json"; KS="0"
  PREDS_ROOT="$GSB_REPO/preds_smoke"
  RUN="$GSB_REPO/runs_smoke/$METHOD/$DS/seed$SEED"; OUT="$PREDS_ROOT/$METHOD/$DS/seed$SEED"
  E_DRDSN=(--max-epoch 2); E_GAN=(--n_epochs 2); E_SD=(--epochs 1); E_DDPM=(--epochs 4 --eval_every 2)
  export GSB_EPOCHS=2
fi
mkdir -p "$RUN" "$OUT"
EXPORT=("$PY" "$GSB_REPO/eval/export_scores.py" --splits "$SPLITS" --out "$OUT" --check_h5 "$H5")

RECIPE="$METHOD"; CAP=""; TSPLITS="$SPLITS"
case "$METHOD" in
  *_cap)   RECIPE="${METHOD%_cap}"; CAP=full ;;
  *_val20) RECIPE="${METHOD%_val20}"; CAP=val20 ;;
  *_cap_sample) RECIPE="${METHOD%_cap_sample}_last_sample" ;;
esac
case "$RECIPE" in summdiff|ddpm_shang|ddpm_shang_noinit) [ -n "$CAP" ] && RECIPE="${RECIPE}_last" ;; esac
if [ -n "$CAP" ]; then
  export GSB_CAPTURE="$RUN/capture"
  if [ "$CAP" = val20 ]; then
    TSPLITS="$GSB_REPO/configs/splits/${DS}_val20_traintest_splits.json"
    [ "${GSB_SMOKE:-0}" = 1 ] && TSPLITS="$GSB_REPO/configs/splits/smoke/${DS}_val20_traintest_splits.json"
  fi
fi
sd_tag() {
  case "$1" in
    summdiff_last) echo "gsb_${DS}_s${SEED}_last_x" ;;
    summdiff_indiv_last) echo "gsb_${DS}_s${SEED}_ind_last_x" ;;
    *) echo "gsb_${DS}_s${SEED}_${1}_x" ;;
  esac
}

case "$RECIPE" in
  dr_dsn)
    cd "$TP/pytorch-vsumm-reinforce"
    for K in $KS; do
      "$PY" main.py -d "$H5" -s "$SPLITS" -m "$MODE" --gpu "${CUDA_VISIBLE_DEVICES:-0}" --save-dir "$RUN/split$K" \
          --split-id "$K" --seed "$SEED" --save-results ${E_DRDSN[@]+"${E_DRDSN[@]}"}
    done
    "${EXPORT[@]}" --format drdsn_h5 --src "$RUN"
    ;;
  sum_gan_aae|ac_sum_gan|sum_gan_aae_noadv)
    NE=100; [ "${GSB_SMOKE:-0}" = 1 ] && NE=2
    E_BATCH=()
    [ "$METHOD" = ac_sum_gan ] && { [ "$DS" = summe ] && E_BATCH=(--batch_size 20) || E_BATCH=(--batch_size 40); }
    [ "$METHOD" = ac_sum_gan ] && cd "$TP/AC-SUM-GAN/model" || cd "$TP/SUM-GAN-AAE/model"
    NO_ADV=0; [ "$METHOD" = sum_gan_aae_noadv ] && NO_ADV=1
    for K in $KS; do
      if [ -f "$RUN/$DSNAME/results/split$K/${DSNAME}_$(( NE - 1 )).json" ]; then
        echo "[md] $METHOD $DS seed$SEED split$K: already trained ($NE epochs on disk), skipped"; continue
      fi
      GSB_NO_ADV="$NO_ADV" GSB_DATASET="$MODE" GSB_H5="$H5" GSB_SPLITS="$SPLITS" GSB_EXP_DIR="$RUN" \
          GSB_SEED="$SEED" "$PY" main.py --split_index "$K" --video_type "$DSNAME" --verbose false \
          ${E_BATCH[@]+"${E_BATCH[@]}"} ${E_GAN[@]+"${E_GAN[@]}"}
    done
    "${EXPORT[@]}" --format apostolidis_json --src "$RUN/$DSNAME/results" --dataset "$DSNAME" --epoch last_finite
    ;;
  h_smae)
    cd "$TP/H-SMAE"
    GSB_SEED="$SEED" GSB_OUT="$RUN" "$PY" main.py -d "$H5" -s "$TSPLITS" -o "$RUN/run"
    "${EXPORT[@]}" --format generic_json --src "$RUN"
    "$PY" "$GSB_REPO/eval/export_scores.py" --splits "$SPLITS" --check_h5 "$H5" --format generic_json --src "$RUN" \
        --pattern "split{k}_besttest.json" --out "$PREDS_ROOT/${METHOD}_besttest/$DS/seed$SEED"
    ;;
  summdiff|summdiff_indiv)
    cd "$TP/SummDiff"
    TAG="gsb_${DS}_s${SEED}_x"; [ "$METHOD" = summdiff_indiv ] && TAG="gsb_${DS}_s${SEED}_ind_x"
    if [ "$DS" = summe ]; then
      ARGS=(--batch_size 20 --epochs 45 --l2_reg 5e-4 --lr 3e-5 --individual True --w 0.2)
    else
      IND=False; [ "$METHOD" = summdiff_indiv ] && IND=True
      ARGS=(--batch_size 40 --epochs 200 --l2_reg 5e-3 --lr 3e-4 --individual "$IND" --dec_layers 3)
    fi
    GSB_SEED="$SEED" GSB_OUT="$RUN" "$PY" main.py --train True --model SummDiff --dataset "$DS" \
        --tag "$TAG" --denoiser latentmlp --sigmoid_temp 2 --eps 1e-3 --n_input_proj 3 \
        --scores_embed learned --train_val True --p_uncond 0.2 --clamp True "${ARGS[@]}" ${E_SD[@]+"${E_SD[@]}"}
    "${EXPORT[@]}" --format generic_json --src "$RUN" --pattern "split{k}_best_ktau_model.json"
    ;;
  summdiff_sample|summdiff_indiv_sample)
    cd "$TP/SummDiff"
    TAG="gsb_${DS}_s${SEED}_x"; [ "$METHOD" = summdiff_indiv_sample ] && TAG="gsb_${DS}_s${SEED}_ind_x"
    if [ "$DS" = summe ]; then
      ARGS=(--batch_size 20 --epochs 45 --l2_reg 5e-4 --lr 3e-5 --individual True --w 0.2)
    else
      IND=False; [ "$METHOD" = summdiff_indiv_sample ] && IND=True
      ARGS=(--batch_size 40 --epochs 200 --l2_reg 5e-3 --lr 3e-4 --individual "$IND" --dec_layers 3)
    fi
    for k in $(seq 1 "${GSB_SAMPLES_K:-20}"); do
      [ -f "$RUN/k$k/split4_best_ktau_model.json" ] && continue
      GSB_SEED=$(( 1000 + k )) GSB_OUT="$RUN/k$k" "$PY" main.py --train False --model SummDiff --dataset "$DS" \
          --tag "$TAG" --denoiser latentmlp --sigmoid_temp 2 --eps 1e-3 --n_input_proj 3 \
          --scores_embed learned --train_val True --p_uncond 0.2 --clamp True "${ARGS[@]}"
    done
    ;;
  ddpm_shang)
    INIT="$PREDS_ROOT/dr_dsn/$DS/seed$SEED"
    [ -f "$INIT/split0.json" ] || { echo "missing DR-DSN scores in $INIT (run dr_dsn first)"; exit 3; }
    for K in $KS; do
      "$PY" "$GSB_REPO/baselines/ddpm_shang/ddpm_scores.py" --h5 "$H5" --splits "$SPLITS" --dataset "$DS" \
          ${ANNO:+--anno "$ANNO"} --val_splits "$VAL_SPLITS" --init_dir "$INIT" --out_dir "$OUT" \
          --split "$K" --seed "$SEED" ${E_DDPM[@]+"${E_DDPM[@]}"}
    done
    ;;
  ddpm_shang_noinit)
    for K in $KS; do
      "$PY" "$GSB_REPO/baselines/ddpm_shang/ddpm_scores.py" --h5 "$H5" --splits "$SPLITS" --dataset "$DS" \
          ${ANNO:+--anno "$ANNO"} --val_splits "$VAL_SPLITS" --out_dir "$OUT" --split "$K" --seed "$SEED" ${E_DDPM[@]+"${E_DDPM[@]}"}
    done
    ;;
  ddpm_shang_sample|ddpm_shang_noinit_sample)
    BASE="${METHOD%_sample}"
    INIT_ARG=(); [ "$BASE" = ddpm_shang ] && INIT_ARG=(--init_dir "$PREDS_ROOT/dr_dsn/$DS/seed$SEED")
    "$PY" "$GSB_REPO/baselines/ddpm_shang/sample_ddpm.py" --h5 "$H5" --splits "$SPLITS" --dataset "$DS" \
        ${ANNO:+--anno "$ANNO"} --ckpt_dir "$PREDS_ROOT/$BASE/$DS/seed$SEED" ${INIT_ARG[@]+"${INIT_ARG[@]}"} \
        --K "${GSB_SAMPLES_K:-20}" --seed $(( 1000 + SEED )) --out_dir "$RUN"
    ;;
  summdiff_last|summdiff_indiv_last)
    cd "$TP/SummDiff"
    TAG=$(sd_tag "$METHOD")
    if [ "$DS" = summe ]; then
      ARGS=(--batch_size 20 --epochs 45 --l2_reg 5e-4 --lr 3e-5 --individual True --w 0.2); EVERY=5
    else
      IND=False; [ "$METHOD" = summdiff_indiv_last ] && IND=True
      ARGS=(--batch_size 40 --epochs 200 --l2_reg 5e-3 --lr 3e-4 --individual "$IND" --dec_layers 3); EVERY=20
    fi
    [ "${GSB_SMOKE:-0}" = 1 ] && EVERY=1
    [ -n "$CAP" ] && EVERY=0
    SD_COMMON=(--model SummDiff --dataset "$DS" --tag "$TAG" --denoiser latentmlp --sigmoid_temp 2 --eps 1e-3
               --n_input_proj 3 --scores_embed learned --train_val True --p_uncond 0.2 --clamp True "${ARGS[@]}")
    FULL="$GSB_REPO/configs/splits/${DS}_full_splits.json"
    if [ "$CAP" = val20 ]; then
      FULL="$GSB_REPO/configs/splits/${DS}_val20_summdiff_splits.json"
      export GSB_CAPTURE_VAL=1
    fi
    if [ ! -f "$RUN/split4_last_model.json" ] || [ "${GSB_SMOKE:-0}" = 1 ]; then
      GSB_SPLIT_FILE="$FULL" GSB_SAVE_LAST=1 GSB_SAVE_EVERY="$EVERY" GSB_SEED="$SEED" GSB_OUT="$RUN" \
          "$PY" main.py --train True "${SD_COMMON[@]}" ${E_SD[@]+"${E_SD[@]}"}
    fi
    "${EXPORT[@]}" --format generic_json --src "$RUN" --pattern "split{k}_last_model.json"
    [ -n "$CAP" ] && { echo "[md] $METHOD $DS seed$SEED -> $OUT"; exit 0; }
    for EP in $(ls "Summaries/SummDiff/${TAG%x}0/epochs" 2>/dev/null); do
      [ -f "$RUN/traj/split4_${EP}.json" ] && continue
      GSB_SPLIT_FILE="$FULL" GSB_TEST_CKPT="epochs/$EP/model.pkl" GSB_SEED="$SEED" GSB_OUT="$RUN/traj" \
          "$PY" main.py --train False "${SD_COMMON[@]}"
    done
    ;;
  summdiff_last_sample|summdiff_indiv_last_sample)
    cd "$TP/SummDiff"
    TAG=$(sd_tag "${METHOD%_sample}")
    if [ "$DS" = summe ]; then
      ARGS=(--batch_size 20 --epochs 45 --l2_reg 5e-4 --lr 3e-5 --individual True --w 0.2)
    else
      IND=False; [ "$METHOD" = summdiff_indiv_last_sample ] && IND=True
      ARGS=(--batch_size 40 --epochs 200 --l2_reg 5e-3 --lr 3e-4 --individual "$IND" --dec_layers 3)
    fi
    for k in $(seq 1 "${GSB_SAMPLES_K:-20}"); do
      [ -f "$RUN/k$k/split4_last_model.json" ] && continue
      GSB_SPLIT_FILE="$GSB_REPO/configs/splits/${DS}_full_splits.json" GSB_TEST_CKPT="last_model/last.pkl" \
      GSB_SEED=$(( 1000 + k )) GSB_OUT="$RUN/k$k" "$PY" main.py --train False --model SummDiff --dataset "$DS" \
          --tag "$TAG" --denoiser latentmlp --sigmoid_temp 2 --eps 1e-3 --n_input_proj 3 \
          --scores_embed learned --train_val True --p_uncond 0.2 --clamp True "${ARGS[@]}"
    done
    ;;
  ddpm_shang_last|ddpm_shang_noinit_last)
    INIT_ARG=()
    if [ "$RECIPE" = ddpm_shang_last ]; then
      INIT="$PREDS_ROOT/dr_dsn/$DS/seed$SEED"
      [ -f "$INIT/split0.json" ] || { echo "missing DR-DSN scores in $INIT (run dr_dsn first)"; exit 3; }
      INIT_ARG=(--init_dir "$INIT")
    fi
    SNAP=50; [ "${GSB_SMOKE:-0}" = 1 ] && SNAP=2
    CAP_ARG=()
    [ -n "$CAP" ] && { SNAP=0; CAP_ARG=(--capture_dir "$GSB_CAPTURE" --capture_last 60); }
    for K in $KS; do
      "$PY" "$GSB_REPO/baselines/ddpm_shang/ddpm_scores.py" --h5 "$H5" --splits "$SPLITS" --dataset "$DS" \
          ${ANNO:+--anno "$ANNO"} --no_val --snap_every "$SNAP" ${INIT_ARG[@]+"${INIT_ARG[@]}"} --out_dir "$OUT" \
          --split "$K" --seed "$SEED" ${CAP_ARG[@]+"${CAP_ARG[@]}"} ${E_DDPM[@]+"${E_DDPM[@]}"}
    done
    ;;
  ddpm_shang_last_sample|ddpm_shang_noinit_last_sample)
    BASE="${METHOD%_sample}"
    INIT_ARG=()
    case "$BASE" in ddpm_shang_last|ddpm_shang_cap) INIT_ARG=(--init_dir "$PREDS_ROOT/dr_dsn/$DS/seed$SEED") ;; esac
    "$PY" "$GSB_REPO/baselines/ddpm_shang/sample_ddpm.py" --h5 "$H5" --splits "$SPLITS" --dataset "$DS" \
        ${ANNO:+--anno "$ANNO"} --ckpt_dir "$PREDS_ROOT/$BASE/$DS/seed$SEED" --ckpt_name "split{k}_last.pt" \
        ${INIT_ARG[@]+"${INIT_ARG[@]}"} --K "${GSB_SAMPLES_K:-20}" --seed $(( 1000 + SEED )) --out_dir "$RUN"
    ;;
  pgl_sum)
    NE=200; [ "${GSB_SMOKE:-0}" = 1 ] && NE=2
    BS=40; [ "$DS" = summe ] && BS=20
    [ "$CAP" = val20 ] && { BS=32; [ "$DS" = summe ] && BS=16; }
    cd "$TP/PGL-SUM"
    for K in $KS; do
      if [ -f "$RUN/$DSNAME/results/split$K/${DSNAME}_$(( NE - 1 )).json" ]; then
        echo "[md] $METHOD $DS seed$SEED split$K: already trained, skipped"; continue
      fi
      GSB_H5="$H5" GSB_SPLITS="$TSPLITS" GSB_EXP_DIR="$RUN" "$PY" model/main.py --split_index "$K" \
          --n_epochs "$NE" --batch_size "$BS" --video_type "$DSNAME" --seed "$SEED"
    done
    "${EXPORT[@]}" --format apostolidis_json --src "$RUN/$DSNAME/results" --dataset "$DSNAME" --epoch last
    ;;
  csta)
    DEV=$("$PY" -c "import torch; print('cuda:0' if torch.cuda.is_available() else 'cpu')")
    E_CSTA=(); [ "${GSB_SMOKE:-0}" = 1 ] && E_CSTA=(--epochs 2)
    "$PY" - "$TSPLITS" "$DSNAME" "$RUN/csta_splits.txt" <<'PYEOF'
import json, sys
folds = json.load(open(sys.argv[1]))
with open(sys.argv[3], "w") as f:
    for k, s in enumerate(folds):
        tr = ",".join(x.split("/")[-1] for x in s["train_keys"]); te = ",".join(x.split("/")[-1] for x in s["test_keys"])
        f.write(f"{sys.argv[2]}/split{k}/{tr}/{te}\n")
PYEOF
    cd "$TP/CSTA"
    GSB_DATASETS="$DSNAME" GSB_H5="$H5" GSB_CSTA_SPLITS="$RUN/csta_splits.txt" GSB_CKPT="$RUN/weight.pt" GSB_OUT="$RUN" \
        "$PY" train.py --seed "$SEED" --device "$DEV" ${E_CSTA[@]+"${E_CSTA[@]}"}
    "${EXPORT[@]}" --format generic_json --src "$RUN"
    "$PY" "$GSB_REPO/eval/export_scores.py" --splits "$SPLITS" --check_h5 "$H5" --format generic_json --src "$RUN" \
        --pattern "split{k}_besttest.json" --out "$PREDS_ROOT/${METHOD}_besttest/$DS/seed$SEED"
    ;;
  vasnet)
    cd "$TP/VASNet"
    GSB_SEED="$SEED" GSB_OUT="$RUN" "$PY" main.py -t -d "$H5" -s "$TSPLITS" -o "$RUN/run"
    "${EXPORT[@]}" --format generic_json --src "$RUN"
    "$PY" "$GSB_REPO/eval/export_scores.py" --splits "$SPLITS" --check_h5 "$H5" --format generic_json --src "$RUN" \
        --pattern "split{k}_besttest.json" --out "$PREDS_ROOT/${METHOD}_besttest/$DS/seed$SEED"
    ;;
  gravit)
    TAUF=5; [ "$DS" = summe ] && TAUF=10
    E_GRAVIT=(); [ "${GSB_SMOKE:-0}" = 1 ] && E_GRAVIT=(--num_epoch 2)
    FEAT="eccv16_dataset_${MODE}_google_pool5"
    mkdir -p "$RUN/data/annotations/$DSNAME"
    ln -sf "$H5" "$RUN/data/annotations/$DSNAME/$FEAT.h5" 2>/dev/null || cp -f "$H5" "$RUN/data/annotations/$DSNAME/$FEAT.h5"
    cd "$TP/GraVi-T"
    GSB_SPLITS="$TSPLITS" GSB_NUM_WORKERS="${GSB_NUM_WORKERS:-8}" "$PY" data/generate_temporal_graphs.py \
        --root_data "$RUN/data" --dataset "$DSNAME" --features "$FEAT" --tauf "$TAUF" --skip_factor 0
    for K in $KS; do
      PYTHONPATH="$TP/GraVi-T${PYTHONPATH:+:$PYTHONPATH}" GSB_SEED="$SEED" GSB_OUT="$RUN/out" "$PY" tools/train_context_reasoning.py \
          --cfg "configs/video-summarization/$DSNAME/SPELL_default.yaml" --split $(( K + 1 )) \
          --root_data "$RUN/data" --root_result "$RUN/results" ${E_GRAVIT[@]+"${E_GRAVIT[@]}"}
    done
    "${EXPORT[@]}" --format generic_json --src "$RUN/out"
    "$PY" "$GSB_REPO/eval/export_scores.py" --splits "$SPLITS" --check_h5 "$H5" --format generic_json --src "$RUN/out" \
        --pattern "split{k}_besttest.json" --out "$PREDS_ROOT/${METHOD}_besttest/$DS/seed$SEED"
    ;;
  *)
    echo "unknown method '$METHOD'" >&2; exit 2 ;;
esac
echo "[md] $METHOD $DS seed$SEED -> $OUT"
