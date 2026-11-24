# Author: Milad Mirjalili - GVIS, University of León
# Project: GenSum - Unified Reproduction Study of Generative Video Summarizers
# Training diagnostics of the last-epoch runs of the diffusion summarizers: training
# progress and divergence.

import argparse
import glob
import json
import os
import re
import sys

import h5py
import numpy as np
from scipy.stats import kendalltau

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval"))
from unified_eval import (f1_against_users, generate_summary, load_tvsum_annotations,
                          rank_correlation, summe_consensus, tvsum_key_to_id, upsample_scores)

H5 = {"tvsum": "tvsum/data/eccv16_dataset_tvsum_google_pool5.h5", "summe": "sumMe/eccv16_dataset_summe_google_pool5.h5"}
ANNO = "tvsum/data/ydata-tvsum50-anno.tsv"
SPLITS = {"tvsum": "configs/splits/tvsum_splits.json", "summe": "configs/splits/summe_splits.json"}
METHODS = ["summdiff_last", "summdiff_indiv_last", "ddpm_shang_last", "ddpm_shang_noinit_last"]


def files_of(repo, runs_dir, preds, method, ds, seed, k):
    if method.startswith("summdiff"):
        d = os.path.join(repo, runs_dir, method, ds, f"seed{seed}")
        init, last = os.path.join(d, f"split{k}_init_model.json"), os.path.join(d, f"split{k}_last_model.json")
    else:
        d = os.path.join(repo, preds, method, ds, f"seed{seed}")
        init, last = os.path.join(d, "traj", f"split{k}_ep000.json"), os.path.join(d, f"split{k}.json")
    traj = {}
    for f in glob.glob(os.path.join(d, "traj", f"split{k}_ep*.json")):
        traj[int(re.search(r"_ep(\d+)\.json$", f).group(1))] = f
    traj.pop(0, None)
    ex = lambda p: p if os.path.exists(p) else None
    return ex(os.path.join(d, f"split{k}_trainlog.json")), ex(init), ex(last), traj


class Scorer:
    def __init__(self, data_root, ds):
        with h5py.File(os.path.join(data_root, H5[ds]), "r") as h5:
            self.videos = {k: {"picks": h5[k]["picks"][...], "n_frames": int(np.array(h5[k]["n_frames"])),
                               "change_points": h5[k]["change_points"][...],
                               "user_summary": h5[k]["user_summary"][...]} for k in h5.keys()}
        if ds == "tvsum":
            ann = load_tvsum_annotations(os.path.join(data_root, ANNO))
            k2i = tvsum_key_to_id(self.videos.keys(), ann)
            self.refs = {k: ann[k2i[k]] for k in self.videos}
        else:
            self.refs = {k: summe_consensus(v["user_summary"]) for k, v in self.videos.items()}
        self.mode = "max" if ds == "summe" else "avg"

    def score(self, preds):
        f1s, taus, n_const, n_nonfin = [], [], 0, 0
        for key, raw in preds.items():
            key = key.split("/")[-1]
            v, raw = self.videos[key], np.asarray(raw, dtype=np.float64)
            finite = raw.size > 0 and bool(np.all(np.isfinite(raw)))
            if not finite:
                n_nonfin += 1
                raw = np.full(max(raw.size, 1), 0.5)
            constant = finite and np.ptp(raw) <= 1e-6 * max(1.0, float(np.abs(raw).max()))
            n_const += int(constant)
            summary = generate_summary(raw, v["change_points"], v["n_frames"], v["picks"])
            f1s.append(f1_against_users(summary, v["user_summary"], self.mode))
            taus.append(0.0 if (constant or not finite) else
                        rank_correlation(upsample_scores(raw, v["picks"], v["n_frames"]), self.refs[key])[0])
        return float(np.mean(f1s)), float(np.mean(taus)), n_const, n_nonfin


def load(p):
    return {k.split("/")[-1]: v for k, v in json.load(open(p, encoding="utf-8")).items()}


def rank_similarity(a, b):
    t = []
    for k in set(a) & set(b):
        x, y = np.asarray(a[k], dtype=np.float64), np.asarray(b[k], dtype=np.float64)
        if np.ptp(x) > 0 and np.ptp(y) > 0 and np.all(np.isfinite(x)) and np.all(np.isfinite(y)):
            t.append(kendalltau(x, y)[0])
    return float(np.mean(t)) if t else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--repo", default=".")
    ap.add_argument("--preds", default="preds")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--out", default="results/LAST_EPOCH_DIAG.md")
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    runs, traj_rows = [], []
    for ds in ("tvsum", "summe"):
        sc = Scorer(a.data_root, ds)
        n_splits = len(json.load(open(os.path.join(a.repo, SPLITS[ds]), encoding="utf-8")))
        for m in METHODS:
            curve = {}
            for s in seeds:
                for k in range(n_splits):
                    log_p, init_p, last_p, traj = files_of(a.repo, a.runs, a.preds, m, ds, s, k)
                    if last_p is None:
                        continue
                    r = {"method": m, "ds": ds, "seed": s, "split": k}
                    if log_p:
                        log = json.load(open(log_p, encoding="utf-8"))
                        loss = np.asarray(log["loss"], dtype=np.float64)
                        r["loss_first"], r["loss_last"] = float(loss[0]), float(loss[-1])
                        r["loss_finite"] = bool(np.all(np.isfinite(loss)))
                        if "val_ktau" in log and log["val_ktau"]:
                            r["fit_first"], r["fit_last"] = float(log["val_ktau"][0]), float(log["val_ktau"][-1])
                    last = load(last_p)
                    r["f1_last"], r["tau_last"], r["const_last"], r["nonfin_last"] = sc.score(last)
                    if init_p:
                        init = load(init_p)
                        r["f1_init"], r["tau_init"], r["const_init"], _ = sc.score(init)
                        r["same_as_init"] = rank_similarity(last, init)
                        curve.setdefault(0, []).append(r["tau_init"])
                    for ep, f in traj.items():
                        curve.setdefault(ep, []).append(sc.score(load(f))[1])
                    flags = []
                    if not r.get("loss_finite", True) or r["nonfin_last"]:
                        flags.append("DIVERGED")
                    flat = "loss_first" in r and r["loss_last"] > 0.95 * r["loss_first"]
                    if flat and r.get("same_as_init", 0) > 0.95:
                        flags.append("NOT-TRAINED")
                    if r["const_last"]:
                        flags.append("CONSTANT")
                    r["flag"] = ",".join(flags) or "ok"
                    runs.append(r)
            if curve:
                traj_rows.append((m, ds, {ep: (float(np.mean(v)), len(v)) for ep, v in sorted(curve.items())}))

    f = lambda x, d=3: "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"
    lines = ["# Training diagnostics of the last-epoch runs", "",
             "Every number is a diagnostic; the reported result is always the last epoch. Raw scores; tau per "
             "annotator (TVSum) or against the user consensus (SumMe). `fit`: SummDiff's own validation Kendall "
             "on the carve-out, which lies inside the training set under this rule. `same as untrained`: mean "
             "Kendall tau between the last-epoch and the untrained test scores (1 = identical ranking; -- when the "
             "untrained network gives constant scores, counted in `constant untrained`).", "",
             "## Per split-run", "",
             "| method | ds | seed | split | loss first | loss last | fit first | fit last | tau untrained | "
             "tau last | F1 untrained | F1 last | same as untrained | constant untrained | constant | non-finite | flag |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in runs:
        lines.append(f"| {r['method']} | {r['ds']} | {r['seed']} | {r['split']} | {f(r.get('loss_first'), 4)} | "
                     f"{f(r.get('loss_last'), 4)} | {f(r.get('fit_first'))} | {f(r.get('fit_last'))} | "
                     f"{f(r.get('tau_init'))} | {f(r['tau_last'])} | {f(r.get('f1_init'), 1)} | {f(r['f1_last'], 1)} | "
                     f"{f(r.get('same_as_init'))} | {r.get('const_init', '--')} | {r['const_last']} | {r['nonfin_last']} | {r['flag']} |")
    lines += ["", "## Flags per method and dataset", "", "| method | ds | split-runs | ok | flagged |", "|---|---|---|---|---|"]
    for m in METHODS:
        for ds in ("tvsum", "summe"):
            rr = [r for r in runs if r["method"] == m and r["ds"] == ds]
            if rr:
                bad = [f"s{r['seed']}/k{r['split']}: {r['flag']}" for r in rr if r["flag"] != "ok"]
                lines.append(f"| {m} | {ds} | {len(rr)} | {len(rr) - len(bad)} | {'; '.join(bad) or '--'} |")
    lines += ["", "## Test tau through training (mean over seeds and splits; diagnostic only, never selected)", ""]
    for m, ds, c in traj_rows:
        lines.append(f"- {m} {ds}: " + ", ".join(f"ep{ep} {v:+.3f} (n={n})" for ep, (v, n) in c.items()))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    open(a.out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines[-12:]))


if __name__ == "__main__":
    main()
