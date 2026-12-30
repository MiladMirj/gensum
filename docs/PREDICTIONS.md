# Frame scores of the paper

`gensum_frame_scores.tar.xz` (40 MB, attached to the release `v1.0-ijcv` of this repository) holds the frame scores
behind Table 7, Fig. 3, and Online Resource 1 (Tables S4, S5, S7, S8), and the last-epoch diffusion runs of Table 8.
Table 9 (VideoXum) is computed from the released VTSUM-BLIP model by `baselines/videoxum/run_vtsum_blip.sh`.
Unpack the archive into the repository root, as `preds/`:

```bash
mkdir -p preds && tar xJf gensum_frame_scores.tar.xz -C preds
```

## Layout

`preds/<run>/<dataset>/seed<k>/split<K>.json` maps every test video of split `K` to one importance score per
sampled frame (the frames of the h5 feature files):

```json
{"video_14": [0.1456, 0.1973, 0.2243, ...], "video_22": [...]}
```

`<dataset>` is `tvsum` or `summe`; seeds 0 to 2 are the three training seeds, or, for the zero-shot MLLMs, the
prompts p0 to p2 (p3 is the reasoning prompt).

## Runs

| `<run>` | Content |
|---|---|
| `<method>__pema` | main checkpoint rule (Table 7) |
| `<method>__final` | last epoch (Online Resource 1, Section S2.1) |
| `<method>_val20__valpema` | early stopping on the 20% validation carve-out (Table S8) |
| `<method>__oracle`, `<method>_besttest` | epoch selected on the test set, as some released code does (Table S5, rows marked with an asterisk; reference only) |
| `ac_sum_gan_trainsel` | AC-SUM-GAN's own label-free selection rule |
| `ddpm_shang_last`, `ddpm_shang_noinit_last`, `summdiff_last`, `summdiff_indiv_last` | diffusion summarizers at the last epoch; `split<K>_std.json` holds the per-frame standard deviation over samples |
| `llm_direct` | direct LLM ratings of LLMVS |
| `qwen25vl7b`, `qwen25vl7b_cot`, `qwen25vl32b_bf16`, `llavaov7b` | zero-shot MLLM ratings read from the token probabilities; `_int` variants use the generated digits; `raw_answers_*.jsonl` keeps the generated text of every window |

The method names follow `docs/REPRODUCING.md`, which also maps every table of the paper to the script that
computes it.

## Re-scoring

```bash
# raw scores, as in Table 7; --score_norm minmax gives the bracketed F-scores of Table S5
python eval/collect.py --repo . --data_root $GSB_DATA_ROOT --score_norm none --preds_dir preds --out_name RESULTS_none
```

The evaluator first checks its anchors (Online Resource 1, Section S2.1), so a wrong dataset file stops it before
any number is printed. The samples of Table 8 are drawn again from the trained networks by
`analysis/sampling_analysis.py`; the networks are not part of this archive.
