# Author: Milad Mirjalili - GVIS, University of León
# Project: GenSum - Unified Reproduction Study of Generative Video Summarizers
# Checks the per-epoch capture of the smoke runs: epochs, test videos, and agreement of the
# captured last epoch with each repository's own export.

import argparse
import glob
import json
import os
import re

import h5py
import numpy as np
from scipy.stats import kendalltau

H5 = {"tvsum": "tvsum/data/eccv16_dataset_tvsum_google_pool5.h5", "summe": "sumMe/eccv16_dataset_summe_google_pool5.h5"}
RUNS = {
    "dr_dsn_cap": ("dr_dsn", 2, False), "h_smae_cap": ("h_smae", 2, False),
    "summdiff_cap": ("summdiff_last", 1, True), "ddpm_shang_cap": ("ddpm_shang_last", 4, True),
    "ddpm_shang_noinit_cap": ("ddpm_shang_noinit_last", 4, True), "vasnet_cap": ("vasnet", 2, False),
    "csta_cap": ("csta", 2, False), "gravit_cap": ("gravit", 2, False), "llmvs_cap": (None, 2, False),
    "summdiff_val20": (None, 1, True), "vasnet_val20": (None, 2, False), "pgl_sum_val20": (None, 2, False),
    "csta_val20": (None, 2, False), "gravit_val20": (None, 2, False), "llmvs_val20": (None, 2, False),
}

NOT_REPRODUCIBLE = {"h_smae_cap"}


def load(p):
    return {k.split("/")[-1]: np.asarray(v, dtype=np.float64) for k, v in json.load(open(p, encoding="utf-8")).items()}


def epochs_of(repo, run, ds="summe", seed=0, k=0):
    if run == "pgl_sum_val20":
        d = os.path.join(repo, "runs_smoke", run, ds, f"seed{seed}", "SumMe", "results", f"split{k}")
        files = {int(re.search(r"_(-?\d+)\.json$", f).group(1)): f for f in glob.glob(os.path.join(d, "SumMe_*.json"))}
        return {e: f for e, f in files.items() if e >= 0}
    d = os.path.join(repo, "runs_smoke", run, ds, f"seed{seed}", "capture", f"split{k}")
    out = {}
    for f in glob.glob(os.path.join(d, "ep*.json")):
        m = re.search(r"ep(\d+)(?:_v(\d+))?\.json$", f)
        e, n = int(m.group(1)), int(m.group(2) or 0)
        if e not in out or n > out[e][0]:
            out[e] = (n, f)
    return {e: f for e, (_, f) in out.items()}


def compare(a, b):
    common = sorted(set(a) & set(b))
    if not common:
        return None, None, 0
    diff = max(float(np.max(np.abs(a[v] - b[v]))) if a[v].shape == b[v].shape else float("inf") for v in common)
    taus = [kendalltau(a[v], b[v])[0] for v in common if np.ptp(a[v]) > 0 and np.ptp(b[v]) > 0 and a[v].shape == b[v].shape]
    return diff, (float(np.nanmean(taus)) if taus else float("nan")), len(common)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", default=os.environ.get("GSB_DATA_ROOT"))
    ap.add_argument("--repo", default=".")
    ap.add_argument("--out", default="results/CAPTURE_SMOKE.md")
    a = ap.parse_args()
    with h5py.File(os.path.join(a.data_root, H5["summe"]), "r") as h5:
        npicks = {k: len(h5[k]["picks"]) for k in h5.keys()}
    canon = json.load(open(os.path.join(a.repo, "configs", "splits", "summe_splits.json"), encoding="utf-8"))[0]
    v20 = json.load(open(os.path.join(a.repo, "configs", "splits", "summe_splits_val20.json"), encoding="utf-8"))[0]
    test = [x.split("/")[-1] for x in canon["test_keys"]]
    val = [x.split("/")[-1] for x in v20["val_keys"]]
    lines = ["# Capture smoke checks (SumMe, seed 0, fold 0)", "",
             "See analysis/capture_smoke_check.py for the four checks. diff = max absolute difference; tau = mean "
             "Kendall tau between the two predictions of a video (1 = same ranking).", "",
             "| run | 1 epochs (expected) | 2 coverage | 3 last capture vs own export | 4 with vs without capture | verdict |",
             "|---|---|---|---|---|---|"]
    n_fail = 0
    for run, (base, E, sampled) in RUNS.items():
        eps = epochs_of(a.repo, run)
        if not eps:
            lines.append(f"| {run} | no capture found | | | | MISSING |")
            n_fail += 1
            continue
        ok1 = sorted(eps) == list(range(E))
        need = test + (val if run.endswith("_val20") else [])
        bad = []
        for e, f in sorted(eps.items()):
            d = load(f)
            bad += [f"ep{e}:{v}" for v in need if v not in d or d[v].shape != (npicks[v],)]
        ok2 = not bad
        own = os.path.join(a.repo, "preds_smoke", run, "summe", "seed0", "split0.json")
        c3 = compare(load(eps[max(eps)]), load(own)) if os.path.exists(own) and eps else (None, None, 0)
        ok3 = c3[0] is not None and (c3[0] <= 1e-5 or sampled)
        c4, ok4 = ("--", None, 0), True
        if base:
            pb = os.path.join(a.repo, "preds_smoke", base, "summe", "seed0", "split0.json")
            if os.path.exists(pb) and os.path.exists(own):
                c4 = compare(load(own), load(pb))
                ok4 = c4[0] <= 1e-5 or (c4[1] is not None and c4[1] > 0.999) or run in NOT_REPRODUCIBLE
            else:
                c4, ok4 = ("missing", None, 0), False
        f = lambda c: "--" if c[0] in ("--", "missing", None) else f"diff {c[0]:.1e}, tau {c[1]:.4f}, {c[2]} videos"
        verdict = "PASS" if ok1 and ok2 and ok3 and ok4 else "CHECK"
        n_fail += verdict != "PASS"
        lines.append(f"| {run} | {len(eps)} ({E}){'' if ok1 else ' MISMATCH'} | "
                     f"{'all ' + str(len(need)) + ' videos, every epoch' if ok2 else 'MISSING ' + ', '.join(bad[:4])} | "
                     f"{f(c3) if c3[0] is not None else 'no export'} | {f(c4) if base else '-- (no base run)'}{' (not reproducible from its seed; judged by code)' if run in NOT_REPRODUCIBLE else ''} | {verdict} |")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    open(a.out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print(f"[md] capture smoke: {len(RUNS) - n_fail} of {len(RUNS)} runs pass -> {a.out}")


if __name__ == "__main__":
    main()
