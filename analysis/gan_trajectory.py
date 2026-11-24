# Author: Milad Mirjalili - GVIS, University of León
# Project: GenSum - Unified Reproduction Study of Generative Video Summarizers
# Follows the test scores of the adversarial summarizers through training, epoch by epoch,
# starting from the untrained network.

import argparse
import glob
import json
import os
import sys

import h5py
import numpy as np
from scipy.stats import kendalltau, rankdata

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval"))
from unified_eval import load_tvsum_annotations, normalise_scores, tvsum_key_to_id, upsample_scores

METHODS = ["sum_gan_aae", "sum_gan_aae_noadv", "ac_sum_gan"]
EPOCHS = [-1, 0, 4, 9, 24, 49, 74, 99]


def tau(scores, video, users):
    if np.ptp(scores) <= 1e-9:
        return 0.0
    n = min(video["n_frames"], users.shape[1])
    pred = upsample_scores(normalise_scores(scores, "minmax"), video["picks"], video["n_frames"])[:n][::15]
    r = rankdata(-pred)
    return float(np.nanmean([kendalltau(r, rankdata(-u[:n][::15]))[0] for u in users]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--repo", default=".")
    ap.add_argument("--out", default="results/GAN_TRAJECTORY.md")
    a = ap.parse_args()
    with h5py.File(os.path.join(a.data_root, "tvsum/data/eccv16_dataset_tvsum_google_pool5.h5"), "r") as h5:
        videos = {k: {"picks": h5[k]["picks"][...], "n_frames": int(np.array(h5[k]["n_frames"]))} for k in h5.keys()}
        anno = load_tvsum_annotations(os.path.join(a.data_root, "tvsum/data/ydata-tvsum50-anno.tsv"))
        k2i = tvsum_key_to_id(h5.keys(), anno)
    lines = ["# Adversarial summarizers: test scores through training (TVSum)", "",
             "Mean over seeds and splits. tau per annotator; spread = mean per-video max-min of the raw scores; "
             "change = mean |score - score at epoch -1| (untrained network).", "",
             "| method | epoch | tau | spread | change | runs |", "|---|---|---|---|---|---|"]
    for m in METHODS:
        for e in EPOCHS:
            taus, spreads, changes = [], [], []
            for d in glob.glob(os.path.join(a.repo, "runs", m, "tvsum", "seed*", "TVSum", "results", "split*")):
                f, f0 = os.path.join(d, f"TVSum_{e}.json"), os.path.join(d, "TVSum_-1.json")
                if not os.path.exists(f):
                    continue
                cur = json.load(open(f, encoding="utf-8"))
                init = json.load(open(f0, encoding="utf-8")) if os.path.exists(f0) else None
                for v, s in cur.items():
                    v = v.split("/")[-1]
                    s = np.asarray(s, dtype=np.float64)
                    if not np.all(np.isfinite(s)) or v not in videos:
                        continue
                    taus.append(tau(s, videos[v], anno[k2i[v]]))
                    spreads.append(float(np.ptp(s)))
                    if init is not None and v in init:
                        changes.append(float(np.mean(np.abs(s - np.asarray(init[v], dtype=np.float64)))))
            if taus:
                lines.append(f"| {m} | {e} | {np.mean(taus):+.4f} | {np.mean(spreads):.4f} | "
                             f"{np.mean(changes) if changes else float('nan'):.4f} | {len(taus)} |")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    open(a.out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
