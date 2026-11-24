# Author: Milad Mirjalili - GVIS, University of León
# Project: GenSum - Unified Reproduction Study of Generative Video Summarizers
# Do diffusion summarizers generate the distribution of the human summaries? Spread,
# coverage, energy distance and best-of-K of the generated samples.

import argparse
import glob
import json
import multiprocessing as mp
import os
import sys
import zlib

import h5py
import numpy as np
from scipy.stats import kendalltau, rankdata

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval"))
from unified_eval import (f1_against_users, generate_summary, load_tvsum_annotations,
                          normalise_scores, tvsum_key_to_id, upsample_scores)

H5 = {"tvsum": "tvsum/data/eccv16_dataset_tvsum_google_pool5.h5", "summe": "sumMe/eccv16_dataset_summe_google_pool5.h5"}
ANNO = "tvsum/data/ydata-tvsum50-anno.tsv"
METHODS = ["summdiff", "summdiff_indiv", "ddpm_shang", "ddpm_shang_noinit",
           "summdiff_last", "summdiff_indiv_last", "ddpm_shang_last", "ddpm_shang_noinit_last",
           "summdiff_cap", "ddpm_shang_cap", "ddpm_shang_noinit_cap"]


def load_samples(repo, method, ds, seed):
    out = {}
    if method.startswith("summdiff"):
        root = os.path.join(repo, "runs", f"{method}_sample", ds, f"seed{seed}")
        kdirs = sorted(glob.glob(os.path.join(root, "k*")), key=lambda p: int(os.path.basename(p)[1:]))
        tag = "last_model" if method.endswith(("_last", "_cap")) else "best_ktau_model"
        for k in range(5):
            per = [json.load(open(os.path.join(d, f"split{k}_{tag}.json"), encoding="utf-8"))
                   for d in kdirs if os.path.exists(os.path.join(d, f"split{k}_{tag}.json"))]
            if per:
                out[k] = {v.split("/")[-1]: np.stack([np.asarray(p[v], dtype=np.float64) for p in per]) for v in per[0]}
    else:
        root = os.path.join(repo, "runs", f"{method}_sample", ds, f"seed{seed}")
        for k in range(5):
            f = os.path.join(root, f"split{k}_samples.npz")
            if os.path.exists(f):
                with np.load(f) as d:
                    out[k] = {v: d[v].astype(np.float64) for v in d.files}
    return out


class Video:
    def __init__(self, g, users_tau):
        self.picks = g["picks"][...]
        self.n_frames = int(np.array(g["n_frames"]))
        self.cps = g["change_points"][...]
        self.user_summary = g["user_summary"][...]
        self.users_tau = users_tau

    def summary(self, s):
        return generate_summary(normalise_scores(s, "minmax"), self.cps, self.n_frames, self.picks)

    def taus(self, s):
        n = min(self.n_frames, self.users_tau.shape[1])
        pred = upsample_scores(normalise_scores(s, "minmax"), self.picks, self.n_frames)[:n][::15]
        r = rankdata(-pred)
        return np.array([kendalltau(r, rankdata(-u[:n][::15]))[0] for u in self.users_tau])

    def f1s(self, s):
        summ = self.summary(s)
        return np.array([f1_against_users(summ, u[None], "avg") for u in self.user_summary])


def agreement(video, s, ds):
    if np.ptp(s) <= 1e-9:
        return np.zeros(len(video.users_tau) if ds == "tvsum" else len(video.user_summary))
    return np.nan_to_num(video.taus(s)) if ds == "tvsum" else video.f1s(s)


def human_human(video, ds):
    if ds == "tvsum":
        U = video.users_tau
        n = U.shape[1]
        r = [rankdata(-u[::15]) for u in U]
        return float(np.mean([kendalltau(r[i], r[j])[0] for i in range(len(r)) for j in range(i + 1, len(r))]))
    us = video.user_summary
    return float(np.mean([f1_against_users(us[i], us[j][None], "avg") for i in range(len(us)) for j in range(i + 1, len(us))]))


def sample_sample(video, S, ds):
    K = len(S)
    if ds == "tvsum":
        n = min(video.n_frames, video.users_tau.shape[1])
        r = [rankdata(-upsample_scores(normalise_scores(s, "minmax"), video.picks, video.n_frames)[:n][::15]) for s in S]
        vals = [kendalltau(r[i], r[j])[0] for i in range(K) for j in range(i + 1, K)]
    else:
        summ = [video.summary(s) for s in S]
        vals = [f1_against_users(summ[i], summ[j][None], "avg") for i in range(K) for j in range(i + 1, K)]
    return float(np.nanmean(vals))


def analyse_video(video, S, ds, rng, draws=1):
    K = len(S)
    mean = S.mean(0)
    A = np.stack([agreement(video, s, ds) for s in S])
    dev = S - mean
    best = A.max(0)
    cov = []
    for _ in range(draws):
        null = np.stack([mean + np.roll(dev[k], rng.integers(1, S.shape[1])) for k in range(K)])
        N = np.stack([agreement(video, s, ds) for s in null])
        cov.append(float((best - N.max(0)).mean()))
    per_k = A.mean(1)
    return {
        "mean": float(agreement(video, mean, ds).mean()),
        "single": float(per_k.mean()),
        "single_sd": float(per_k.std()),
        "best_of_k": float(per_k.max()),
        "coverage": float(np.mean(cov)),
        "cov_draws": cov,
        "ss": sample_sample(video, S, ds),
        "hh": human_human(video, ds),
        "spread": float(S.std(0).mean()),
    }


def task_rng(method, ds, seed):
    return np.random.default_rng([zlib.crc32(f"{method}/{ds}".encode()), seed])


_VIDEOS = {}


def _load_videos(data_root):
    for ds in ("tvsum", "summe"):
        with h5py.File(os.path.join(data_root, H5[ds]), "r") as h5:
            anno = k2i = None
            if ds == "tvsum":
                anno = load_tvsum_annotations(os.path.join(data_root, ANNO))
                k2i = tvsum_key_to_id(h5.keys(), anno)
            _VIDEOS[ds] = {k: Video(h5[k], anno[k2i[k]] if ds == "tvsum" else None) for k in h5.keys()}


def run_task(args):
    repo, method, ds, seed, draws = args
    samples = load_samples(repo, method, ds, seed)
    rng = task_rng(method, ds, seed)
    videos = _VIDEOS[ds]
    vals = [analyse_video(videos[v], S, ds, rng, draws) for k in sorted(samples) for v, S in samples[k].items()]
    if not vals:
        return method, ds, seed, None, 0, 0
    agg = {m: float(np.mean([x[m] for x in vals])) for m in vals[0] if m != "cov_draws"}
    per_draw = np.mean([x["cov_draws"] for x in vals], axis=0)
    agg["cov_se"] = float(per_draw.std(ddof=1) / np.sqrt(len(per_draw))) if len(per_draw) > 1 else float("nan")
    n_k = max(len(S) for split in samples.values() for S in split.values())
    return method, ds, seed, agg, len(vals), n_k


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_root", required=True)
    p.add_argument("--repo", default=".")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--out", default="results/SAMPLING.md")
    p.add_argument("--null_draws", type=int, default=10, help="draws of the shifted control per video")
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    a = p.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    tasks = [(a.repo, m, ds, s, a.null_draws) for ds in ("tvsum", "summe") for m in METHODS for s in seeds]
    _load_videos(a.data_root)
    if a.workers > 1:
        with mp.get_context("fork").Pool(a.workers) as pool:
            done = pool.map(run_task, tasks, chunksize=1)
    else:
        done = [run_task(t) for t in tasks]
    rows = []
    for ds in ("tvsum", "summe"):
        for method in METHODS:
            per_seed = [(agg, nv, nk) for m, d, s, agg, nv, nk in done if m == method and d == ds and agg]
            if not per_seed:
                continue
            agg = {q: (np.mean([r[0][q] for r in per_seed]), np.std([r[0][q] for r in per_seed])) for q in per_seed[0][0]}
            n_vid, n_k = per_seed[-1][1], max(r[2] for r in per_seed)
            rows.append((method, ds, len(per_seed), n_k, n_vid, agg))
            print(f"[md] {method} {ds}: {len(per_seed)} seeds, K={n_k}, {n_vid} slots per seed", flush=True)

    f = lambda m, s: f"{m:.3f} +- {s:.3f}"
    lines = ["# Sampling distribution of diffusion summarizers", "",
             "Agreement = Kendall tau per annotator (TVSum) / F1 per user summary in [0, 100] (SumMe); "
             "mean +- std over seeds. See analysis/sampling_analysis.py for the definitions. Coverage: "
             f"{a.null_draws} draws of the shifted control per video, one random generator per (method, dataset, "
             "seed); `coverage MC se` = Monte Carlo standard error over the draws (mean over seeds).", "",
             "| method | dataset | seeds | K | mean | single | single sd (over k) | best-of-K | best-of-K premium | "
             "coverage vs shifted null | coverage MC se | sample-sample | human-human | per-frame spread |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for method, ds, ns, K, nv, g in rows:
        lines.append(f"| {method} | {ds} | {ns} | {K} | {f(*g['mean'])} | {f(*g['single'])} | {f(*g['single_sd'])} | "
                     f"{f(*g['best_of_k'])} | {g['best_of_k'][0] - g['single'][0]:+.3f} | {f(*g['coverage'])} | "
                     f"{g['cov_se'][0]:.3f} | {f(*g['ss'])} | {f(*g['hh'])} | {f(*g['spread'])} |")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    open(a.out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
