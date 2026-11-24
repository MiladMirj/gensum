# Author: Milad Mirjalili - GVIS, University of León
# Project: GenSum - Unified Reproduction Study of Generative Video Summarizers
# Diagnostic: how much other checkpoint rules (last epoch, oracle, EMA) would move each
# trained method, from the files the runs saved.

import argparse
import glob
import json
import multiprocessing as mp
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "eval"))
from last_epoch_diagnostics import Scorer, files_of, load
from unified_eval import rank_correlation, upsample_scores

DSNAME = {"tvsum": "TVSum", "summe": "SumMe"}
EVERY_EPOCH = ["sum_gan_aae", "sum_gan_aae_noadv", "ac_sum_gan", "pgl_sum"]
SNAPSHOTS = ["summdiff_last", "summdiff_indiv_last", "ddpm_shang_last", "ddpm_shang_noinit_last"]
RELEASED = ["h_smae", "llmvs", "vasnet", "csta", "gravit"]
PEMA_DECAY = 0.9
_SC = {}


def tau_of(sc, key, raw):
    v, raw = sc.videos[key], np.asarray(raw, dtype=np.float64)
    if raw.size == 0 or not np.all(np.isfinite(raw)) or np.ptp(raw) <= 1e-6 * max(1.0, float(np.abs(raw).max())):
        return 0.0
    return float(rank_correlation(upsample_scores(raw, v["picks"], v["n_frames"]), sc.refs[key])[0])


def mean_tau(sc, preds):
    return float(np.mean([tau_of(sc, k, s) for k, s in preds.items()])) if preds else float("nan")


def finite(preds):
    return all(np.all(np.isfinite(np.asarray(s, dtype=np.float64))) for s in preds.values())


def epoch_files(repo, m, ds, seed, k):
    d = os.path.join(repo, "runs", m, ds, f"seed{seed}", DSNAME[ds], "results", f"split{k}")
    out = {}
    for f in glob.glob(os.path.join(d, f"{DSNAME[ds]}_*.json")):
        e = int(re.search(r"_(-?\d+)\.json$", f).group(1))
        if e >= 0:
            out[e] = f
    return out


def run_task(args):
    repo, m, ds, seed = args
    sc = _SC[ds]
    rows = []
    for k in range(5):
        rep_p = os.path.join(repo, "preds", m, ds, f"seed{seed}", f"split{k}.json")
        if not os.path.exists(rep_p):
            continue
        r = {"method": m, "ds": ds, "seed": seed, "split": k, "reported": mean_tau(sc, load(rep_p))}
        if m in EVERY_EPOCH:
            files = epoch_files(repo, m, ds, seed, k)
            if files:
                eps = sorted(files)
                traj = {e: load(files[e]) for e in eps}
                taus = {e: mean_tau(sc, traj[e]) for e in eps}
                r["final"], r["n_saved"], r["last_ep"] = taus[eps[-1]], len(eps), eps[-1]
                r["oracle_ep"] = max(taus, key=taus.get)
                r["oracle"] = taus[r["oracle_ep"]]
                t = eps[-1]
                w = np.array([PEMA_DECAY ** (t - e) for e in eps])
                w /= w.sum()
                pema = {v: sum(wi * np.asarray(traj[e][v], dtype=np.float64) for wi, e in zip(w, eps)) for v in traj[t]}
                r["pema"] = mean_tau(sc, pema)
                r["final_div"], r["pema_div"] = not finite(traj[t]), not finite(pema)
        elif m in SNAPSHOTS:
            _, _, last_p, traj_f = files_of(repo, "runs", "preds", m, ds, seed, k)
            taus = {e: mean_tau(sc, load(f)) for e, f in traj_f.items()}
            if last_p and taus:
                t_last = mean_tau(sc, load(last_p))
                r["final"], r["n_saved"], r["last_ep"] = t_last, len(taus), max(taus)
                best = max(taus, key=taus.get)
                r["oracle_ep"], r["oracle"] = (best, taus[best]) if taus[best] >= t_last else (max(taus), t_last)
        elif m in RELEASED:
            bt = os.path.join(repo, "preds", f"{m}_besttest", ds, f"seed{seed}", f"split{k}.json")
            if os.path.exists(bt):
                r["released"] = mean_tau(sc, load(bt))
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", default=os.environ.get("GSB_DATA_ROOT"))
    ap.add_argument("--repo", default=".")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--out", default="results/CHECKPOINT_RULES.md")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    a = ap.parse_args()
    for ds in DSNAME:
        _SC[ds] = Scorer(a.data_root, ds)
    seeds = [int(s) for s in a.seeds.split(",")]
    tasks = [(a.repo, m, ds, s) for ds in DSNAME for m in EVERY_EPOCH + SNAPSHOTS + RELEASED for s in seeds]
    if a.workers > 1:
        with mp.get_context("fork").Pool(a.workers) as pool:
            done = pool.map(run_task, tasks, chunksize=1)
    else:
        done = [run_task(t) for t in tasks]
    rows = [r for rr in done for r in rr]

    f = lambda x: "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:+.3f}"
    mean = lambda rr, q: float(np.mean([r[q] for r in rr])) if rr and all(q in r for r in rr) else None
    lines = ["# Checkpoint rules on the saved trajectories (diagnostic)", "",
             "Kendall tau, unified evaluator, raw scores; mean over split-runs. `oracle` reads the test annotations "
             "and is an upper bound over the saved epochs, never a result. `pema` = prediction EMA (decay 0.9) at "
             "the last epoch, only where every epoch is saved. `released` = the epoch that the released code "
             "selects on the test fold. See analysis/checkpoint_rules.py.", "",
             "| method | ds | split-runs | reported | final | pema | diverged final / pema | oracle | oracle - reported "
             "| saved epochs per run | oracle epoch, median [min, max] / last | released (test-selected) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for ds in DSNAME:
        for m in EVERY_EPOCH + SNAPSHOTS + RELEASED:
            rr = [r for r in rows if r["method"] == m and r["ds"] == ds]
            if not rr:
                continue
            orc, rep = mean(rr, "oracle"), mean(rr, "reported")
            if "oracle_ep" in rr[0]:
                oe = [r["oracle_ep"] for r in rr]
                ep = f"{int(np.median(oe))} [{min(oe)}, {max(oe)}] / {rr[0]['last_ep']}"
                ns = f"{min(r['n_saved'] for r in rr)}-{max(r['n_saved'] for r in rr)}"
            else:
                ep = ns = "--"
            div = (f"{sum(r['final_div'] for r in rr)} / {sum(r['pema_div'] for r in rr)}"
                   if all("pema_div" in r for r in rr) else "--")
            lines.append(f"| {m} | {ds} | {len(rr)} | {f(rep)} | {f(mean(rr, 'final'))} | {f(mean(rr, 'pema'))} | {div} | "
                         f"{f(orc)} | {f(None if orc is None else orc - rep)} | {ns} | {ep} | {f(mean(rr, 'released'))} |")
    lines += ["", "## Per split-run", "", "| method | ds | seed | split | reported | final | pema | oracle | oracle epoch |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['method']} | {r['ds']} | {r['seed']} | {r['split']} | {f(r['reported'])} | "
                     f"{f(r.get('final'))} | {f(r.get('pema'))} | {f(r.get('oracle'))} | {r.get('oracle_ep', '--')} |")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    open(a.out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print(f"[md] checkpoint rules: {len(rows)} split-runs -> {a.out}")


if __name__ == "__main__":
    main()
