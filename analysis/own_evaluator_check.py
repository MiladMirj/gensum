# Author: Milad Mirjalili - GVIS, University of León
# Project: GenSum - Unified Reproduction Study of Generative Video Summarizers
# Compares the evaluation printed by each repository during our runs with the unified
# evaluator on the exported predictions of the same runs.

import argparse
import glob
import re

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default="outputs/cluster")
    a = ap.parse_args()
    got = {}
    for f in sorted(glob.glob(f"{a.logs}/gsb-gen_*.out")):
        t = open(f, encoding="utf-8", errors="replace").read()
        m = re.search(r"task \d+ -> method=(\S+) dataset=(\S+) seed=(\d+)", t)
        if not m:
            continue
        method, ds, seed = m.groups()
        if method == "dr_dsn":
            v = [float(x) for x in re.findall(r"Average F-score ([\d.]+)%", t)]
            if len(v) == 5:
                got.setdefault((method, ds), []).append(np.mean(v))
        elif method == "h_smae":
            per_split = re.split(r"Starting training", t)[1:]
            last, best = [], []
            for seg in per_split:
                ep = [(float(x), float(y)) for x, y in re.findall(r"Test F-score avg/max: ([\d.]+)/([\d.]+)", seg)]
                if ep:
                    last.append(ep[-1][0] * 100)
                    best.append(ep[-1][1] * 100)
            if len(last) == 5:
                got.setdefault(("h_smae (own, last epoch)", ds), []).append(np.mean(last))
                got.setdefault(("h_smae (own, best test epoch)", ds), []).append(np.mean(best))
        elif method == "summdiff":
            blocks = re.findall(r"TEST RESULT on \S*best_ktau_model\S*:\s*\n\s*TEST MRSum F-score ([\d.]+)[^\n]*\n\s*TEST MRSum KTau ([-\d.]+)", t)
            if len(blocks) >= 5:
                b = blocks[-5:]
                got.setdefault(("summdiff F1 (own)", ds), []).append(np.mean([float(x) for x, _ in b]))
                got.setdefault(("summdiff tau (own)", ds), []).append(np.mean([float(y) for _, y in b]))
    print("| repository evaluator | dataset | seeds | own value (mean +- sd over seeds) |")
    print("|---|---|---|---|")
    for (k, ds), v in sorted(got.items()):
        print(f"| {k} | {ds} | {len(v)} | {np.mean(v):.3f} +- {np.std(v):.3f} |")


if __name__ == "__main__":
    main()
