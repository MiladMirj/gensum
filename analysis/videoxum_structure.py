# Author: Milad Mirjalili - GVIS, University of León
# Project: GenSum - Unified Reproduction Study of Generative Video Summarizers
# VideoXum targets read from the files: origin of the text summaries and the video-summary
# F1 reachable from the caption timestamps alone.

import argparse
import json
import os

import numpy as np


def f1(p, g):
    tp = (p & g).sum()
    if tp == 0:
        return 0.0
    prec, rec = tp / p.sum(), tp / g.sum()
    return 2 * prec * rec / (prec + rec)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--window", type=int, default=4, help="seconds per event (median annotator clip: 4.03 s)")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    rng15 = np.random.default_rng(1)
    vx = lambda s: json.load(open(os.path.join(a.data_root, "videoxum", f"{s}_videoxum.json"), encoding="utf-8"))
    cap = lambda s: json.load(open(os.path.join(a.data_root, "ActivityNet", "captions", f"{s}.json"), encoding="utf-8"))
    te, tr = vx("test"), vx("train")
    v1, v2, tn = cap("val_1"), cap("val_2"), cap("train")

    norm = lambda sents: [s.strip() for s in sents]
    for name, split, ref in (("test vs val_1", te, v1), ("test vs val_2", te, v2), ("train vs train", tr, tn)):
        hit = [e for e in split if e["video_id"] in ref]
        same = sum(norm(ref[e["video_id"]]["sentences"]) == norm(e["tsum"]) for e in hit)
        print(f"[md] text source {name}: {len(split)} videos, {len(hit)} in the caption file, {same} identical")

    inside = total = 0
    for e in te:
        for (s, t), clips in zip(e["timestamps"], e["vsum"]):
            for c, d in clips:
                total += 1
                inside += (c >= s - 1e-6) and (d <= t + 1e-6)
    print(f"[md] annotator clips inside their sentence span: {inside}/{total}")

    L = a.window
    res = {k: [] for k in ("human_loo", "event_centre", "event_start", "event_end", "uniform", "random")}
    for e in te:
        oh = np.array(e["vsum_onehot"], dtype=bool)
        A, T = oh.shape

        def win(c):
            s = max(0, min(T - L, int(round(c - L / 2))))
            x = np.zeros(T, bool)
            x[s:s + L] = True
            return x

        cen, st, en = (np.zeros(T, bool) for _ in range(3))
        for s, t in e["timestamps"]:
            s, t = max(0.0, min(s, T)), max(0.0, min(t, T))
            cen |= win((s + t) / 2)
            st |= win(s + L / 2)
            en |= win(t - L / 2)
        k = max(1, int(round(oh.sum(1).mean())))
        uni = np.zeros(T, bool)
        uni[np.linspace(0, T - 1, k).round().astype(int)] = True
        rnd = np.zeros(T, bool)
        rnd[rng.choice(T, k, replace=False)] = True
        for name, p in (("event_centre", cen), ("event_start", st), ("event_end", en), ("uniform", uni), ("random", rnd)):
            res[name].append(np.mean([f1(p, oh[i]) for i in range(A)]))
        T5 = min(T, 512)
        k15 = min(T5, int(T5 * 0.15) + 1)
        u15 = np.zeros(T5, bool)
        u15[np.linspace(0, T5 - 1, k15).round().astype(int)] = True
        r15 = np.zeros(T5, bool)
        r15[rng15.choice(T5, k15, replace=False)] = True
        for name, p in (("uniform_15pct", u15), ("random_15pct", r15)):
            res.setdefault(name, []).append(np.mean([f1(p, oh[i, :T5]) for i in range(A)]))
        res.setdefault("annot_fraction", []).append(float(oh.sum(1).mean() / T))
        res.setdefault("rule_fraction", []).append(float(cen.sum() / T))
        cs = [int(min(T5 - 1, max(0, round((max(0.0, min(s, T)) + max(0.0, min(t, T))) / 2))))
              for s, t in e["timestamps"] if s < T5] or [T5 // 2]
        c15 = np.zeros(T5, bool)
        r = 0
        while c15.sum() < k15:
            for c in cs:
                for j in (c - r, c + r):
                    if 0 <= j < T5 and c15.sum() < k15:
                        c15[j] = True
            r += 1
        res.setdefault("event_centre_15pct", []).append(np.mean([f1(c15, oh[i, :T5]) for i in range(A)]))
        res["human_loo"].append(np.mean([np.mean([f1(oh[i], oh[j]) for j in range(A) if j != i]) for i in range(A)]))

    for name, v in res.items():
        v = np.asarray(v)
        bs = [rng.choice(v, len(v)).mean() for _ in range(a.boot)]
        print(f"[md] F1 {name:13s} {100 * v.mean():6.2f}  95% CI [{100 * np.percentile(bs, 2.5):.2f}, "
              f"{100 * np.percentile(bs, 97.5):.2f}]  n={len(v)}")


if __name__ == "__main__":
    main()
