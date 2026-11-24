# Author: Milad Mirjalili - GVIS, University of León
# Project: GenSum - Unified Reproduction Study of Generative Video Summarizers
# Paired video-level comparisons between methods: mean difference, bootstrap 95% interval
# and Wilcoxon p for F1 and Kendall's tau.

import argparse
import glob
import json
import os
import sys
import zlib

import h5py
import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval"))
from unified_eval import (f1_against_users, generate_summary, load_tvsum_annotations,
                          normalise_scores, rank_correlation, summe_consensus, tvsum_key_to_id, upsample_scores)

H5 = {"tvsum": "tvsum/data/eccv16_dataset_tvsum_google_pool5.h5", "summe": "sumMe/eccv16_dataset_summe_google_pool5.h5"}
ANNO = "tvsum/data/ydata-tvsum50-anno.tsv"
SPLITS = {"tvsum": "configs/splits/tvsum_splits.json", "summe": "configs/splits/summe_splits.json"}
PAIRS = [
    ("sum_gan_aae", "sum_gan_aae_noadv", "adversarial game (RQ2)"),
    ("llmvs", "llm_direct", "trained aggregator vs direct LLM ratings (Sec. 6.2)"),
    ("llmvs", "summdiff", "the two highest rank correlations (RQ1)"),
    ("summdiff", "ddpm_shang", "pure-noise vs warm-start diffusion (RQ1)"),
    ("ddpm_shang", "ddpm_shang_noinit", "warm start of the DDPM (RQ1)"),
    ("qwen25vl7b_cot", "qwen25vl7b", "reasoning step, prompt 3 vs prompt 0 (RQ4)"),
    ("llavaov7b", "qwen25vl7b@all", "second MLLM family, same three prompts (RQ4)"),
    ("llmvs", "gravit", "best generative vs strongest discriminative reference (RQ1)"),
    ("summdiff", "gravit", "diffusion vs strongest discriminative reference (RQ1)"),
    ("llmvs", "csta", "best generative vs CSTA (RQ1)"),
    ("summdiff_indiv", "summdiff", "SummDiff on individual vs averaged TVSum annotators (RQ3)"),
]
EXTRA_PAIRS = [
    ("qwen25vl7b@all", "csta", "zero-shot 7B MLLM (three prompts) vs CSTA (RQ1)"),
    ("qwen25vl32b", "csta", "zero-shot 32B MLLM, expected ratings, vs CSTA (RQ1)"),
    ("qwen25vl32b_int", "csta", "zero-shot 32B MLLM, digits, vs CSTA (RQ1)"),
    ("qwen25vl32b_bf16@all", "csta", "zero-shot 32B MLLM in bf16 (three prompts), expected ratings, vs CSTA (RQ1)"),
    ("qwen25vl32b_bf16_int@all", "csta", "zero-shot 32B MLLM in bf16 (three prompts), digits, vs CSTA (RQ1)"),
    ("qwen25vl32b_bf16@all", "qwen25vl7b@all", "model size, 32B (bf16) vs 7B, same three prompts (RQ4)"),
]
LAST_PAIRS = [
    ("llmvs", "summdiff_last", "the two highest rank correlations, last-epoch rule (RQ1)"),
    ("summdiff_last", "ddpm_shang_last", "SummDiff vs our DDPM, last-epoch rule (RQ1)"),
    ("ddpm_shang_last", "ddpm_shang_noinit_last", "warm start of the DDPM, last-epoch rule (RQ1)"),
    ("summdiff_last", "gravit", "diffusion vs strongest discriminative reference, last-epoch rule (RQ1)"),
    ("summdiff_last", "csta", "diffusion vs CSTA, last-epoch rule (RQ1)"),
    ("summdiff_indiv_last", "summdiff_last", "SummDiff on individual vs averaged TVSum annotators, last-epoch rule (RQ3)"),
    ("summdiff_last", "summdiff", "SummDiff: last epoch on the whole training set vs validation-selected"),
    ("ddpm_shang_last", "ddpm_shang", "our DDPM: last epoch on the whole training set vs validation-selected"),
]
FLOOR = "floor:random"
_PEMA = {m: f"{m}__pema" for m in ("sum_gan_aae", "sum_gan_aae_noadv", "ac_sum_gan", "pgl_sum")}
_PEMA.update({m: f"{m}_cap__pema" for m in ("dr_dsn", "h_smae", "summdiff", "ddpm_shang", "ddpm_shang_noinit", "llmvs",
                                            "vasnet", "csta", "gravit")})
_VAL = {m: f"{m}_val20__valpema" for m in ("summdiff", "llmvs", "vasnet", "pgl_sum", "csta", "gravit")}
_SUPERVISED_CLAIMS = [("llmvs", "summdiff"), ("llmvs", "gravit"), ("summdiff", "gravit"), ("llmvs", "csta"),
                      ("summdiff", "csta")]
_MLLM = [("qwen25vl7b@all", "zero-shot 7B MLLM (three prompts)"), ("qwen25vl32b_bf16@all", "zero-shot 32B MLLM (bf16)"),
         ("qwen25vl32b_bf16_int@all", "zero-shot 32B MLLM (bf16), digits")]
RULE_PAIRS = (
    [(_PEMA[m], FLOOR, f"level vs random selection, pema") for m in _PEMA]
    + [(_VAL[m], FLOOR, f"level vs random selection, val_pema") for m in _VAL]
    + [(_PEMA["sum_gan_aae"], _PEMA["sum_gan_aae_noadv"], "adversarial game, pema (RQ2)"),
       (_PEMA["llmvs"], "llm_direct", "trained aggregator vs direct LLM ratings, pema (Sec. 6.2)"),
       (_PEMA["summdiff"], _PEMA["ddpm_shang"], "SummDiff vs our DDPM, pema (RQ1)"),
       (_PEMA["ddpm_shang"], _PEMA["ddpm_shang_noinit"], "warm start of the DDPM, pema (RQ1)")]
    + [(_PEMA[a], _PEMA[b], f"{a} vs {b}, pema (RQ1)") for a, b in _SUPERVISED_CLAIMS]
    + [(_VAL[a], _VAL[b], f"{a} vs {b}, val_pema (RQ1)") for a, b in _SUPERVISED_CLAIMS]
    + [(m, _PEMA["csta"], f"{w} vs CSTA, pema (RQ4)") for m, w in _MLLM]
    + [(m, _VAL["csta"], f"{w} vs CSTA, val_pema (RQ4)") for m, w in _MLLM]
    + [(_VAL[m], f"{m}_val20__pema", f"{m}: val_pema vs pema on the same carve-out runs (rule effect)") for m in _VAL]
    + [(_VAL[m], _PEMA[m], f"{m}: the two honest rules as reported (val_pema, 32 or 16 training videos, vs pema)")
       for m in _VAL]
)
RQ3_PAIRS = [
    ("summdiff_indiv_last", "summdiff_cap__final",
     "SummDiff on individual vs averaged TVSum annotators, last epoch of the job24 run (RQ3)"),
]


def pair_rng(seed, A, B, ds, idx):
    return np.random.default_rng([seed, zlib.crc32(f"{A}|{B}|{ds}".encode()), idx])


def per_video(repo, method, ds, videos, splits, refs, score_norm, seeds_only=None):
    vals = {}
    mode = "max" if ds == "summe" else "avg"
    if method == FLOOR:
        from unified_eval import random_f1
        keys = sorted({t.split("/")[-1] for s in splits for t in s["test_keys"]})
        return {k: (random_f1(videos[k], mode, np.random.default_rng(int(k.split("_")[-1])), 100), 0.0) for k in keys}
    all_seeds = method.endswith("@all")
    method = method[:-len("@all")] if all_seeds else method
    seed_dirs = sorted(glob.glob(os.path.join(repo, "preds", method, ds, "seed*")))
    if method == "qwen25vl7b" and not all_seeds:
        seed_dirs = [d for d in seed_dirs if d.endswith("seed0")]
    mode = "max" if ds == "summe" else "avg"
    for sd in seed_dirs:
        for k, split in enumerate(splits):
            p = os.path.join(sd, f"split{k}.json")
            if not os.path.exists(p):
                continue
            preds = json.load(open(p, encoding="utf-8"))
            for key in (t.split("/")[-1] for t in split["test_keys"]):
                v, raw = videos[key], np.asarray(preds[key], dtype=np.float64)
                finite = raw.size > 0 and bool(np.all(np.isfinite(raw)))
                if not finite:
                    raw = np.full(max(raw.size, 1), 0.5)
                constant = finite and np.ptp(raw) <= 1e-6 * max(1.0, float(np.abs(raw).max()))
                scores = normalise_scores(raw, score_norm)
                summary = generate_summary(scores, v["change_points"], v["n_frames"], v["picks"])
                f1 = f1_against_users(summary, v["user_summary"], mode)
                if constant or not finite:
                    tau = 0.0
                else:
                    tau = rank_correlation(upsample_scores(scores, v["picks"], v["n_frames"]), refs[key])[0]
                vals.setdefault(key, []).append((f1, tau))
    return {k: tuple(np.mean(np.asarray(x), axis=0)) for k, x in vals.items()}


def paired(a, b, idx, rng, n_boot):
    common = sorted(set(a) & set(b))
    if len(common) < 5:
        return None
    d = np.array([a[v][idx] - b[v][idx] for v in common])
    boot = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    dz = d.mean() / d.std(ddof=1) if d.std(ddof=1) > 0 else float("nan")
    return d.mean(), lo, hi, p, dz, len(d)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--repo", default=".")
    ap.add_argument("--score_norm", default="none", help="none (the raw scores, as in the survey's claims) or minmax")
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/PAIRED_STATS.md")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    rng_extra = np.random.default_rng(a.seed + 1)
    rng_last = np.random.default_rng(a.seed + 2)
    lines = ["# Paired video-level comparisons (bootstrap over videos, Wilcoxon signed-rank)", "",
             f"Scores: {a.score_norm}. One paired difference per test video (mean over seeds and splits); "
             f"{a.n_boot} bootstrap resamples; dz = mean(d) / sd(d).", "",
             "| comparison | A | B | dataset | metric | mean A - B | 95% CI | Wilcoxon p | dz | videos |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for ds in ("tvsum", "summe"):
        with h5py.File(os.path.join(a.data_root, H5[ds]), "r") as h5:
            videos = {k: {"picks": h5[k]["picks"][...], "n_frames": int(np.array(h5[k]["n_frames"])),
                          "change_points": h5[k]["change_points"][...], "user_summary": h5[k]["user_summary"][...]}
                      for k in h5.keys()}
        if ds == "tvsum":
            ann = load_tvsum_annotations(os.path.join(a.data_root, ANNO))
            k2i = tvsum_key_to_id(videos.keys(), ann)
            refs = {k: ann[k2i[k]] for k in videos}
        else:
            refs = {k: summe_consensus(v["user_summary"]) for k, v in videos.items()}
        splits = json.load(open(os.path.join(a.repo, SPLITS[ds]), encoding="utf-8"))
        cache = {}
        for A, B, what, r_ in ([(*x, rng) for x in PAIRS] + [(*x, rng_extra) for x in EXTRA_PAIRS]
                               + [(*x, rng_last) for x in LAST_PAIRS] + [(*x, None) for x in RULE_PAIRS + RQ3_PAIRS]):
            for m in (A, B):
                if m not in cache:
                    cache[m] = per_video(a.repo, m, ds, videos, splits, refs, a.score_norm)
            if not cache[A] or not cache[B]:
                lines.append(f"| {what} | {A} | {B} | {ds} | -- | missing predictions | | | | |")
                continue
            for idx, metric in ((0, "F1"), (1, "tau")):
                r = paired(cache[A], cache[B], idx, r_ if r_ is not None else pair_rng(a.seed + 3, A, B, ds, idx),
                           a.n_boot)
                if r is None:
                    lines.append(f"| {what} | {A} | {B} | {ds} | {metric} | too few paired videos | | | | |")
                    continue
                mean, lo, hi, p, dz, n = r
                fmt = "{:+.2f}" if metric == "F1" else "{:+.3f}"
                lines.append(f"| {what} | {A} | {B} | {ds} | {metric} | {fmt.format(mean)} | "
                             f"[{fmt.format(lo)}, {fmt.format(hi)}] | {p:.3g} | {dz:+.2f} | {n} |")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    open(a.out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
