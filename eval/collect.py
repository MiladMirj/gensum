# Author: Milad Mirjalili - GVIS, University of León
# Project: GenSum - Unified Reproduction Study of Generative Video Summarizers
# Re-scores every prediction directory with the unified evaluator and writes the results tables
# (mean over splits per seed, then mean and standard deviation over seeds).

import argparse
import glob
import json
import os
import sys
from argparse import Namespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unified_eval import evaluate

H5 = {"tvsum": "tvsum/data/eccv16_dataset_tvsum_google_pool5.h5",
      "summe": "sumMe/eccv16_dataset_summe_google_pool5.h5"}
ANNO = {"tvsum": "tvsum/data/ydata-tvsum50-anno.tsv", "summe": None}
METRICS = ["f1", "por", "kendall_tau", "spearman_rho"]


def fmt(values, scale=1.0, digits=1):
    values = [v * scale for v in values if v is not None]
    if not values:
        return "--"
    if len(values) == 1:
        return f"{values[0]:.{digits}f}"
    return f"{np.mean(values):.{digits}f} +- {np.std(values):.{digits}f}"


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default=".")
    p.add_argument("--data_root", required=True)
    p.add_argument("--score_norm", default="minmax")
    p.add_argument("--random_draws", type=int, default=20)
    p.add_argument("--preds_dir", default="preds", help="preds (grid) or preds_smoke (job_smoke)")
    p.add_argument("--out_name", default="RESULTS", help="results/<out_name>.md and <out_name>_runs.json")
    args = p.parse_args()

    rows, runs = {}, []
    for seed_dir in sorted(glob.glob(os.path.join(args.repo, args.preds_dir, "*", "*", "seed*"))):
        method, dataset = seed_dir.replace("\\", "/").split("/")[-3:-1]
        if dataset not in H5 or not glob.glob(os.path.join(seed_dir, "split*.json")):
            continue
        splits = os.path.join(args.repo, "configs", "splits", f"{dataset}_splits.json")
        smoke_splits = os.path.join(args.repo, "configs", "splits", "smoke", f"{dataset}_splits.json")
        if "smoke" in args.preds_dir and os.path.exists(smoke_splits):
            splits = smoke_splits
        res = evaluate(Namespace(
            h5=os.path.join(args.data_root, H5[dataset]),
            splits=splits,
            pred_dir=seed_dir, dataset=dataset,
            anno=os.path.join(args.data_root, ANNO[dataset]) if ANNO[dataset] else None,
            random_draws=args.random_draws, seed=0, score_norm=args.score_norm, out=None))
        res.update(method=method, seed_dir=seed_dir, n_splits=len(res["splits"]))
        runs.append(res)
        rows.setdefault((method, dataset), []).append(res)

    os.makedirs(os.path.join(args.repo, "results"), exist_ok=True)
    json.dump(runs, open(os.path.join(args.repo, "results", "all_runs.json" if args.out_name == "RESULTS" else f"{args.out_name}_runs.json"), "w"), indent=1)
    lines = [f"# Results (score_norm = {args.score_norm}; mean over the evaluated splits, +- std over seeds)", "",
             "| method | dataset | seeds | splits | F1 | PoR | Kendall tau | Spearman rho | tau (binary summary, SumMe) | constant | NaN |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for (method, dataset), res in sorted(rows.items()):
        get = lambda m: [r.get(f"mean_{m}") for r in res]
        lines.append(f"| {method} | {dataset} | {len(res)} | {min(r['n_splits'] for r in res)} | "
                     f"{fmt(get('f1'))} | {fmt(get('por'))} | {fmt(get('kendall_tau'), digits=3)} | "
                     f"{fmt(get('spearman_rho'), digits=3)} | {fmt(get('kendall_tau_summary'), digits=3)} | "
                     f"{sum(r.get('n_constant', 0) for r in res)}/{sum(r.get('n_test', 0) for r in res)} | "
                     f"{sum(r.get('n_nonfinite', 0) for r in res)} |")
    ref_path = os.path.join(args.repo, "configs", "published_reference.json")
    refs = json.load(open(ref_path, encoding="utf-8")) if os.path.exists(ref_path) else {}
    tol = {"f1": 3.0, "kendall_tau": 0.03, "spearman_rho": 0.03}
    rep = []
    for (method, dataset), res in sorted(rows.items()):
        ref = refs.get(method, {}).get(dataset, {})
        for metric, published in ref.items():
            ours = [r.get(f"mean_{metric}") for r in res if r.get(f"mean_{metric}") is not None]
            if not ours:
                continue
            delta = float(np.mean(ours)) - published
            verdict = "OK" if abs(delta) <= tol[metric] else "CHECK"
            por = [r.get("mean_por") for r in res if r.get("mean_por") is not None]
            if metric == "f1" and por and np.mean(por) <= 102:
                verdict = "NO-SIGNAL (PoR<=102)"
            n_const = sum(r.get("n_constant", 0) for r in res)
            n_nan = sum(r.get("n_nonfinite", 0) for r in res)
            if n_const or n_nan:
                verdict = f"DEGENERATE ({n_const} constant, {n_nan} NaN)"
            if min(r["n_splits"] for r in res) < 5:
                verdict = "SMOKE (not comparable)"
            d = 1 if metric == "f1" else 3
            rep.append(f"| {method} | {dataset} | {metric} | {np.mean(ours):.{d}f} | {published:.{d}f} | "
                       f"{delta:+.{d}f} | {verdict} | {refs[method]['source']} |")
    if rep:
        lines += ["", f"## Reproduction check (score_norm = {args.score_norm}; compare with `none` for F1)", "",
                  "| method | dataset | metric | ours | published | delta | verdict | source |",
                  "|---|---|---|---|---|---|---|---|"] + rep
    lines += ["", "Sanity: a trained method should have PoR > 100 (better than random summaries on the same split);",
              "PoR near 100 or tau/rho near 0 means the scores carry no signal (failed run or wrong export).",
              "`constant` = test videos whose predictions are constant, `NaN` = test videos with non-finite",
              "predictions (a diverged run; scored as constant). tau = rho = 0 for both by convention. For a",
              "trained method a non-zero count is a failed run or export; for the zero-shot integer ablation",
              "(`*_int`) `constant` counts videos on which the model gave every shot the same rating."]
    open(os.path.join(args.repo, "results", f"{args.out_name}.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"[md] collected {len(runs)} runs into results/{args.out_name}.md")


if __name__ == "__main__":
    main()
