# Author: Milad Mirjalili - GVIS, University of León
# Project: GenSum - Unified Reproduction Study of Generative Video Summarizers
# How the zero-shot MLLMs rate shots: constant outputs, digit distribution, extra ratings,
# and position bias, per model and prompt.

import argparse
import itertools
import json
import os
import re

import h5py
import numpy as np
from scipy.stats import kendalltau, spearmanr

H5 = {"tvsum": "tvsum/data/eccv16_dataset_tvsum_google_pool5.h5", "summe": "sumMe/eccv16_dataset_summe_google_pool5.h5"}
MODELS = ["qwen25vl7b", "qwen25vl32b",
          "qwen25vl7b_cot",
          "llavaov7b",
          "qwen25vl32b_bf16"]
NUMBER = r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])"


def shot_gt(g):
    picks, gts = g["picks"][...], g["gtscore"][...]
    out = []
    for a, b in g["change_points"][...]:
        m = (picks >= a) & (picks <= b)
        out.append(float(gts[m].mean()) if m.any() else np.nan)
    return np.array(out)


def load(repo, model, ds, p):
    d = os.path.join(repo, "preds", model, ds, f"seed{p}")
    cache_f, raw_f = os.path.join(d, "shot_scores_cache_v4.json"), os.path.join(d, "raw_answers_v4.jsonl")
    if not os.path.exists(cache_f):
        return None, []
    cache = json.load(open(cache_f, encoding="utf-8"))
    raw = [json.loads(line) for line in open(raw_f, encoding="utf-8")] if os.path.exists(raw_f) else []
    return cache, raw


def residual_position_corr(r, gt):
    ok = np.isfinite(gt)
    r, gt = np.asarray(r)[ok], gt[ok]
    if len(r) < 4 or np.ptp(r) == 0:
        return np.nan
    pos = np.linspace(0, 1, len(r))
    A = np.stack([gt, np.ones_like(gt)], 1)
    res = r - A @ np.linalg.lstsq(A, r, rcond=None)[0]
    return spearmanr(res, pos)[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--repo", default=".")
    ap.add_argument("--prompts", default="0,1,2,3")
    ap.add_argument("--out", default="results/MLLM_RATINGS.md")
    a = ap.parse_args()
    prompts = [int(x) for x in a.prompts.split(",")]
    lines = ["# Zero-shot MLLM shot ratings: ties, digits, alignment, position and prompts", ""]
    rows, prow = [], []
    for ds in ("tvsum", "summe"):
        with h5py.File(os.path.join(a.data_root, H5[ds]), "r") as h5:
            gt = {k: shot_gt(h5[k]) for k in h5.keys()}
        for model in MODELS:
            caches = {}
            for p in prompts:
                cache, raw = load(a.repo, model, ds, p)
                if cache is None:
                    continue
                caches[p] = cache
                vids = sorted(cache)
                arg = {v: np.asarray(cache[v]["argmax"]) for v in vids}
                exp = {v: np.asarray(cache[v]["expected"]) for v in vids}
                const_arg = np.mean([np.ptp(arg[v]) <= 1e-9 for v in vids])
                const_exp = np.mean([np.ptp(exp[v]) <= 1e-9 for v in vids])
                dist_arg = np.mean([len(np.unique(np.round(arg[v], 6))) / len(arg[v]) for v in vids])
                dist_exp = np.mean([len(np.unique(np.round(exp[v], 6))) / len(exp[v]) for v in vids])
                digits, extra, mass, nonint = [], 0, [], []
                for r in raw:
                    m = re.search(r'"scores"\s*:\s*\[([^\]]*)\]', r.get("answer", ""), re.S)
                    listed = [float(x) for x in re.findall(NUMBER, m.group(1))] if m else []
                    extra += len(listed) > r["n_shots"]
                    digits += [int(x) for x in listed[:r["n_shots"]] if float(x).is_integer() and 0 <= x <= 9]
                    mass.append(r.get("digit_mass", np.nan))
                    e = np.asarray(r.get("expected", []), dtype=float)
                    nonint += list(np.abs(e - np.round(e)) > 0.05)
                hist = np.bincount(digits, minlength=10) / max(len(digits), 1)
                ent = float(-(hist[hist > 0] * np.log2(hist[hist > 0])).sum())
                pos_exp = np.nanmean([residual_position_corr(exp[v], gt[v]) for v in vids])
                pos_arg = np.nanmean([residual_position_corr(arg[v], gt[v]) for v in vids])
                pos_gt = np.nanmean([spearmanr(gt[v][np.isfinite(gt[v])], np.arange(np.isfinite(gt[v]).sum()))[0]
                                     for v in vids if np.isfinite(gt[v]).sum() > 3])
                rows.append(f"| {model} | {ds} | {p} | {len(vids)} | {len(raw)} | {const_arg:.2f} / {const_exp:.2f} | "
                            f"{dist_arg:.2f} / {dist_exp:.2f} | {hist[0]:.2f} / {hist[9]:.2f} | {ent:.2f} | "
                            f"{extra / max(len(raw), 1):.2f} | {np.nanmean(mass):.3f} | {np.mean(nonint) if nonint else np.nan:.2f} | "
                            f"{pos_arg:+.3f} / {pos_exp:+.3f} | {pos_gt:+.3f} |")
            for p, q in itertools.combinations(sorted(caches), 2):
                common = sorted(set(caches[p]) & set(caches[q]))
                for kind in ("argmax", "expected"):
                    t = [kendalltau(caches[p][v][kind], caches[q][v][kind])[0] for v in common]
                    prow.append(f"| {model} | {ds} | {p} vs {q} | {kind} | {np.nanmean(t):.3f} | {len(common)} |")
    crow = []
    for ds in ("tvsum", "summe"):
        c0, _ = load(a.repo, "qwen25vl7b", ds, 0)
        c3, _ = load(a.repo, "qwen25vl7b_cot", ds, 3)
        if c0 is None or c3 is None:
            continue
        common = sorted(set(c0) & set(c3))
        for kind in ("argmax", "expected"):
            t = [kendalltau(c0[v][kind], c3[v][kind])[0] for v in common]
            crow.append(f"| {ds} | {kind} | {np.nanmean(t):.3f} | {len(common)} |")
    lines += ["## Reasoning step (Kendall tau between prompt 0 and prompt 3 of the 7B model, mean over videos)", "",
              "| dataset | reading | tau | videos |", "|---|---|---|---|"] + crow + [""]
    lines += ["| model | dataset | prompt | videos | windows | constant videos (argmax / expected) | "
              "distinct share (argmax / expected) | share of 0 / 9 | digit entropy (bits) | windows listing extra | "
              "digit mass | non-integer expected | position corr. after GT (argmax / expected) | GT position corr. |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"] + rows
    lines += ["", "## Prompt sensitivity (Kendall tau between the shot ratings of two prompts, mean over videos)", "",
              "| model | dataset | prompts | reading | tau | videos |", "|---|---|---|---|---|---|"] + prow
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    open(a.out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
