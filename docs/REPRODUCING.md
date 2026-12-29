# Reproducing the results

All commands run from the repository root, after `make all` (see the main README). Set the two roots first:

```bash
export GSB_REPO="$PWD"
export GSB_DATA_ROOT=/path/to/datasets      # holds tvsum/, sumMe/, ActivityNet/
```

Every training run is one method, one dataset (`tvsum` or `summe`) and one seed (`0`, `1`, `2`), over the five
canonical splits of `configs/splits/`. The paper used one NVIDIA A100 40 GB per run; the run times are in
Table S6 (Online Resource 1 of the paper). Keep the console output of each run (for example with `| tee`), since
`analysis/verify_training.py` reads the training logs.

## 0. Gate check

```bash
make check        # the evaluator must reproduce TVSum 62.5394 / 63.6531 and SumMe 64.2493 (oracle F1)
```

## 1. Trained methods

`baselines/run_method.sh <method> <dataset> <seed>` trains and tests one method and exports its scores to
`preds/<method>/<dataset>/seed<seed>/split{K}.json`. Set `GSB_SMOKE=1` for a one-split, few-epoch check.

| Method (paper) | `<method>` |
|---|---|
| DR-DSN | `dr_dsn` |
| SUM-GAN-AAE / without adversary | `sum_gan_aae` / `sum_gan_aae_noadv` |
| AC-SUM-GAN | `ac_sum_gan` |
| H-SMAE | `h_smae` |
| SummDiff / on individual TVSum annotators | `summdiff` / `summdiff_indiv` |
| Shang et al., our DDPM reimplementation / without warm start | `ddpm_shang` / `ddpm_shang_noinit` |
| PGL-SUM, CSTA, VASNet, VideoSAGE | `pgl_sum`, `csta`, `vasnet`, `gravit` |

Suffixes select the run families of the checkpoint rules (`configs/RULES.md`):

| Suffix | Run |
|---|---|
| `_cap` | the method's own recipe on the canonical folds, with the test predictions of every epoch captured |
| `_val20` | the recipe trained on the 20% validation carve-out, every epoch scoring validation and test videos |
| `_last` | diffusion summarizers trained on the whole training set, scored at the last epoch |
| `_sample`, `_cap_sample` | K reverse-diffusion samples per test video (`GSB_SAMPLES_K=20`) |

Runs used by the paper (each for both datasets and seeds 0, 1, 2):

```bash
# main rule (prediction EMA); SUM-GAN-AAE, its ablation, AC-SUM-GAN and PGL-SUM write every epoch themselves
for m in dr_dsn_cap h_smae_cap summdiff_cap ddpm_shang_cap ddpm_shang_noinit_cap vasnet_cap csta_cap gravit_cap \
         sum_gan_aae sum_gan_aae_noadv ac_sum_gan pgl_sum; do
  bash baselines/run_method.sh "$m" tvsum 0
done
# second rule (validation selection), supervised methods
for m in summdiff_val20 vasnet_val20 pgl_sum_val20 csta_val20 gravit_val20; do bash baselines/run_method.sh "$m" tvsum 0; done
# samples of the diffusion summarizers (RQ3), from the runs above
GSB_SAMPLES_K=20 bash baselines/run_method.sh summdiff_cap_sample tvsum 0
# SummDiff trained on individual TVSum annotators
bash baselines/run_method.sh summdiff_indiv_last tvsum 0
GSB_SAMPLES_K=20 bash baselines/run_method.sh summdiff_indiv_last_sample tvsum 0
```

## 2. LLMVS and the direct LLM ratings

The released LLMVS embeddings are no longer available, so they are regenerated (needs access to the gated
Llama-2-13B-chat weights on Hugging Face; `make assets-llmvs`).

```bash
PY=.venv-mllm/bin/python
for ds in tvsum summe; do                                   # TVSum: add --anno <ydata-tvsum50-anno.tsv>
  $PY baselines/llmvs_embed/generate_embeddings.py embed --dataset $ds --h5 <h5 of $ds> \
      --video_dir <videos of $ds> --out_dir runs/llmvs_embed/$ds
  $PY baselines/llmvs_embed/generate_embeddings.py merge --dataset $ds --h5 <h5 of $ds> \
      --out_dir runs/llmvs_embed/$ds --llmvs_dir third_party/LLMVS
  .venv/bin/python baselines/llmvs_embed/export_llm_direct.py $ds  # direct LLM ratings -> preds/llm_direct
done
bash baselines/llmvs/run_llmvs.sh cap tvsum 0               # main rule; modes cap and val20, seeds 0 to 2
bash baselines/llmvs/run_llmvs.sh val20 tvsum 0             # second rule
```

`embed` accepts `--shard i --n_shards n` to split a dataset over several GPUs.

## 3. Zero-shot multimodal LLMs

```bash
PY=.venv-mllm/bin/python
# Qwen2.5-VL-7B, prompts p0 to p2 (the prompt id is written as the seed)
$PY baselines/mllm_zeroshot/qwen_vl_zeroshot.py --h5 $GSB_DATA_ROOT/tvsum/data/eccv16_dataset_tvsum_google_pool5.h5 \
    --dataset tvsum --video_dir $GSB_DATA_ROOT/tvsum/video --anno $GSB_DATA_ROOT/tvsum/data/ydata-tvsum50-anno.tsv \
    --splits configs/splits/tvsum_splits.json --model Qwen/Qwen2.5-VL-7B-Instruct --dtype bfloat16 \
    --prompt_id 0 --out_dir preds/qwen25vl7b/tvsum/seed0 --argmax_out_dir preds/qwen25vl7b_int/tvsum/seed0
# reasoning step (p3): --prompt_id 3 --max_new_tokens 2048, outputs preds/qwen25vl7b_cot[_int]/<ds>/seed3
# Qwen2.5-VL-32B, p0, 4-bit on one GPU: --model Qwen/Qwen2.5-VL-32B-Instruct --load_4bit, outputs preds/qwen25vl32b[_int]
# LLaVA-OneVision-7B, p0 to p2: baselines/mllm_zeroshot/llava_ov_zeroshot.py with the same arguments and
#   --model llava-hf/llava-onevision-qwen2-7b-ov-hf, outputs preds/llavaov7b[_int]
```

For SumMe use `--h5 $GSB_DATA_ROOT/sumMe/eccv16_dataset_summe_google_pool5.h5 --video_dir $GSB_DATA_ROOT/sumMe/videos`
and no `--anno`.

## 4. VideoXum

```bash
bash baselines/videoxum/run_vtsum_blip.sh                    # released VTSUM-BLIP checkpoint, VideoXum evaluator
.venv/bin/python analysis/videoxum_structure.py --data_root $GSB_DATA_ROOT
.venv-videoxum/bin/python analysis/v2t_floors.py --videoxum third_party/videoxum \
    --captions $GSB_DATA_ROOT/ActivityNet/captions --run runs/vtsum_blip_tt
```

## 5. Checkpoint rules, results tables, and analyses

```bash
PY=.venv/bin/python
$PY eval/test_rules.py                                       # rule implementation checks
$PY analysis/apply_rules.py --data_root $GSB_DATA_ROOT --repo .   # writes preds/<run>__{pema,valpema,final,oracle}
for norm in minmax none; do                                  # Tables 7 and S5
  $PY eval/collect.py --repo . --data_root $GSB_DATA_ROOT --score_norm $norm --preds_dir preds --out_name RESULTS_$norm
done
$PY analysis/paired_bootstrap.py --data_root $GSB_DATA_ROOT --repo . --score_norm none --out results/PAIRED_STATS.md
$PY analysis/sampling_analysis.py --data_root $GSB_DATA_ROOT --repo . --null_draws 10 --out results/SAMPLING.md
$PY analysis/coverage_synthetic.py
$PY analysis/mllm_rating_analysis.py --data_root $GSB_DATA_ROOT --repo . --out results/MLLM_RATINGS.md
$PY analysis/checkpoint_rules.py --data_root $GSB_DATA_ROOT --repo . --out results/CHECKPOINT_RULES.md
$PY analysis/last_epoch_diagnostics.py --data_root $GSB_DATA_ROOT --repo . --out results/LAST_EPOCH_DIAG.md
$PY analysis/gan_trajectory.py --data_root $GSB_DATA_ROOT --repo . --out results/GAN_TRAJECTORY.md
$PY analysis/verify_training.py --logs <directory of the run logs> --out results/TRAINING_CHECK.md
$PY analysis/fig_por_tau.py --style ijcv                     # Fig. 3
```

| Paper | Produced by |
|---|---|
| Table 7, Table S5 (complete results) | `eval/collect.py` after `analysis/apply_rules.py` |
| Table 8 (sampling) | `analysis/sampling_analysis.py` |
| Table 9 (VideoXum) | `baselines/videoxum/run_vtsum_blip.sh`, `analysis/videoxum_structure.py`, `analysis/v2t_floors.py` |
| Table S4 (MLLM ratings) | `analysis/mllm_rating_analysis.py` |
| Online Resource 1, Section S2.1 (last epoch) | `eval/collect.py` on the `__pema` and `__final` predictions; other rules: `analysis/checkpoint_rules.py` |
| Table S7 (paired comparisons) | `analysis/paired_bootstrap.py` |
| Table S8 (early stopping) | `eval/collect.py` on the `__valpema` predictions |
| Table S9 (synthetic coverage) | `analysis/coverage_synthetic.py` |
| Fig. 3 | `analysis/fig_por_tau.py` |
| Online Resource 1, Section S2.5 (notes on each method) | `analysis/ac_sum_gan_trainsel.py`, `analysis/csta_untrained.py`, `analysis/ddpm_diagnostics.py`, `analysis/own_evaluator_check.py` |

Each script has `--help` for its options.
