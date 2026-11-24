# Author: Milad Mirjalili - GVIS, University of León
# Project: GenSum - Unified Reproduction Study of Generative Video Summarizers
# Applies the checkpoint rules to the per-epoch predictions and writes each rule's result
# as a prediction set, scored like any method.

import argparse
import glob
import json
import multiprocessing as mp
import os
import re
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "eval"))
from last_epoch_diagnostics import Scorer
from rules import prediction_ema, val_pema_epoch
from unified_eval import rank_correlation, upsample_scores

DSNAME = {"tvsum": "TVSum", "summe": "SumMe"}
APOSTOLIDIS = ["sum_gan_aae", "sum_gan_aae_noadv", "ac_sum_gan", "pgl_sum", "pgl_sum_val20"]
CAPTURE = ["dr_dsn_cap", "h_smae_cap", "summdiff_cap", "ddpm_shang_cap", "ddpm_shang_noinit_cap", "llmvs_cap",
           "vasnet_cap", "csta_cap", "gravit_cap",
           "summdiff_val20", "llmvs_val20", "vasnet_val20", "csta_val20", "gravit_val20"]
_SC = {}


def point(sc, key, raw):
    v, raw = sc.videos[key], np.asarray(raw, dtype=np.float64)
    if raw.size == 0 or not np.all(np.isfinite(raw)):
        return float("nan")
    if np.ptp(raw) <= 1e-6 * max(1.0, float(np.abs(raw).max())):
        return 0.0
    return float(rank_correlation(upsample_scores(raw, v["picks"], v["n_frames"]), sc.refs[key])[0])


def trajectory(repo, run, ds, seed, k, runs_dir="runs"):
    out = {}
    if run in APOSTOLIDIS:
        d = os.path.join(repo, runs_dir, run, ds, f"seed{seed}", DSNAME[ds], "results", f"split{k}")
        for f in glob.glob(os.path.join(d, f"{DSNAME[ds]}_*.json")):
            e = int(re.search(r"_(-?\d+)\.json$", f).group(1))
            if e >= 0:
                out[e] = f
    else:
        d = os.path.join(repo, runs_dir, run, ds, f"seed{seed}", "capture", f"split{k}")
        passes = {}
        for f in glob.glob(os.path.join(d, "ep*.json")):
            m = re.search(r"ep(\d+)(?:_v(\d+))?\.json$", f)
            e, n = int(m.group(1)), int(m.group(2) or 0)
            if n >= passes.get(e, (-1, None))[0]:
                passes[e] = (n, f)
        out = {e: f for e, (_, f) in passes.items()}
    return {e: {kk.split("/")[-1]: v for kk, v in json.load(open(f, encoding="utf-8")).items()}
            for e, f in sorted(out.items())}


def run_task(args):
    repo, run, ds, seed, runs_dir, preds_dir = args
    sc = _SC[ds]
    canon = json.load(open(os.path.join(repo, "configs", "splits", f"{ds}_splits.json"), encoding="utf-8"))
    val20 = json.load(open(os.path.join(repo, "configs", "splits", f"{ds}_splits_val20.json"), encoding="utf-8"))
    rows, preds = [], {}
    for k in range(len(canon)):
        traj = trajectory(repo, run, ds, seed, k, runs_dir)
        if not traj:
            continue
        eps = sorted(traj)
        test = [x.split("/")[-1] for x in canon[k]["test_keys"]]
        val = [x.split("/")[-1] for x in val20[k]["val_keys"]] if run.endswith("_val20") else []
        need = test + val
        missing = sorted({v for e in eps for v in need if v not in traj[e]})
        r = {"run": run, "ds": ds, "seed": seed, "split": k, "epochs": [eps[0], eps[-1]], "n_epochs": len(eps),
             "contiguous": eps == list(range(eps[0], eps[-1] + 1)), "missing_videos": missing}
        if missing:
            r["error"] = "videos missing from the capture"
            rows.append(r)
            continue
        T = {v: np.stack([np.asarray(traj[e][v], dtype=np.float64) for e in eps]) for v in need}
        out = {"pema": {v: prediction_ema(T[v]) for v in test}, "final": {v: T[v][-1] for v in test}}
        test_curve = [np.mean([0.0 if np.isnan(p) else p for p in (point(sc, v, T[v][i]) for v in test)])
                      for i in range(len(eps))]
        best = int(np.argmax(test_curve))
        out["oracle"] = {v: T[v][best] for v in test}
        r["oracle_epoch"] = eps[best]
        if val:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                curve = np.nanmean(np.array([[point(sc, v, T[v][i]) for v in val] for i in range(len(eps))]), axis=1)
            chosen = val_pema_epoch(curve)
            r["val_curve"] = [None if not np.isfinite(x) else round(float(x), 6) for x in curve]
            if chosen is None:
                r["val_pema_epoch"] = None
                out["valpema"] = {v: np.full(T[v].shape[1], np.nan) for v in test}
            else:
                r["val_pema_epoch"] = eps[chosen]
                out["valpema"] = {v: prediction_ema(T[v], chosen) for v in test}
        for rule, p in out.items():
            r[f"{rule}_nonfinite"] = int(sum(not np.all(np.isfinite(x)) for x in p.values()))
            preds.setdefault(rule, {})[k] = {v: [float(z) for z in x] for v, x in p.items()}
        rows.append(r)
    for rule, per_split in preds.items():
        d = os.path.join(repo, preds_dir, f"{run}__{rule}", ds, f"seed{seed}")
        os.makedirs(d, exist_ok=True)
        for k, p in per_split.items():
            json.dump(p, open(os.path.join(d, f"split{k}.json"), "w"))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", default=os.environ.get("GSB_DATA_ROOT"))
    ap.add_argument("--repo", default=".")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--runs", default=",".join(APOSTOLIDIS + CAPTURE))
    ap.add_argument("--runs_dir", default="runs", help="runs_smoke for the smoke runs")
    ap.add_argument("--preds_dir", default="preds", help="preds_smoke for the smoke runs")
    ap.add_argument("--out", default="results/RULES_APPLIED.md")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    a = ap.parse_args()
    for ds in DSNAME:
        _SC[ds] = Scorer(a.data_root, ds)
    tasks = [(a.repo, r, ds, int(s), a.runs_dir, a.preds_dir) for r in a.runs.split(",") for ds in DSNAME
             for s in a.seeds.split(",")]
    if a.workers > 1:
        with mp.get_context("fork").Pool(a.workers) as pool:
            done = pool.map(run_task, tasks, chunksize=1)
    else:
        done = [run_task(t) for t in tasks]
    rows = [r for rr in done for r in rr]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(rows, open(os.path.join(os.path.dirname(os.path.abspath(a.out)), "rule_selections.json"), "w"), indent=0)

    lines = ["# Checkpoint rules applied (configs/RULES.md)", "",
             "One row per run and dataset over its split-runs. `epochs`: saved epochs per split-run (0-based); "
             "`val_pema epoch`: the epoch chosen on the carve-out's validation curve, median [min, max]; `oracle epoch`: "
             "the epoch with the highest mean test tau (diagnostic). Non-finite: split-runs whose prediction under the "
             "rule holds a non-finite value (counted, scored as constant, never replaced).", "",
             "| run | ds | split-runs | epochs | contiguous | missing videos | val_pema epoch | val_pema diverged | "
             "oracle epoch | non-finite pema / final / valpema |", "|---|---|---|---|---|---|---|---|---|---|"]
    med = lambda x: f"{int(np.median(x))} [{min(x)}, {max(x)}]" if x else "--"
    for run in a.runs.split(","):
        for ds in DSNAME:
            rr = [r for r in rows if r["run"] == run and r["ds"] == ds]
            if not rr:
                continue
            ok = [r for r in rr if "error" not in r]
            vp = [r["val_pema_epoch"] for r in ok if r.get("val_pema_epoch") is not None]
            nf = lambda q: sum(r.get(f"{q}_nonfinite", 0) > 0 for r in ok)
            lines.append(
                f"| {run} | {ds} | {len(rr)} | {min(r['epochs'][0] for r in rr)}-{max(r['epochs'][1] for r in rr)} "
                f"({min(r['n_epochs'] for r in rr)}-{max(r['n_epochs'] for r in rr)}) | "
                f"{sum(r['contiguous'] for r in rr)}/{len(rr)} | {sum(bool(r['missing_videos']) for r in rr)} | "
                f"{med(vp) if run.endswith('_val20') else '--'} | "
                f"{sum(r.get('val_pema_epoch', 0) is None for r in ok) if run.endswith('_val20') else '--'} | "
                f"{med([r['oracle_epoch'] for r in ok])} | {nf('pema')} / {nf('final')} / "
                f"{nf('valpema') if run.endswith('_val20') else '--'} |")
    errs = [r for r in rows if "error" in r]
    lines += ["", f"Split-runs with an error: {len(errs)}"] + [f"- {r['run']} {r['ds']} seed{r['seed']} split{r['split']}: "
                                                               f"{r['error']} {r['missing_videos'][:5]}" for r in errs]
    open(a.out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print(f"[md] rules applied: {len(rows)} split-runs, {len(errs)} with an error -> {a.out}")


if __name__ == "__main__":
    main()
