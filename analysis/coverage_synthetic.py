# Author: Milad Mirjalili - GVIS, University of León
# Project: GenSum - Unified Reproduction Study of Generative Video Summarizers
# Synthetic check of the coverage statistic and the energy distance on annotations with a
# known structure (CPU, no dataset).

import argparse
import os

import numpy as np
from scipy.stats import kendalltau, rankdata

T, U = 200, 20
CASES = {
    "unimodal": dict(locs=[0.30], w=[1.0], width=0.05),
    "bimodal": dict(locs=[0.25, 0.75], w=[0.5, 0.5], width=0.05),
    "bimodal, 80/20": dict(locs=[0.25, 0.75], w=[0.8, 0.2], width=0.05),
    "four modes": dict(locs=[0.20, 0.35, 0.55, 0.70], w=[0.25] * 4, width=0.07),
}
SAMPLERS = ["faithful", "mode dropping", "collapsed", "unaligned spread"]
KS = [1, 5, 10, 20, 50]
X = np.linspace(0, 1, T)


def bump(loc, width, height=1.0):
    return height * np.exp(-0.5 * ((X - loc) / width) ** 2)


def smooth_noise(rng, scale, n=6):
    out = np.zeros(T)
    for _ in range(n):
        out += rng.normal(0, scale) * bump(rng.uniform(0, 1), rng.uniform(0.03, 0.10))
    return out


def make_video(rng, case):
    base = sum(rng.uniform(0.2, 0.6) * bump(rng.uniform(0, 1), rng.uniform(0.05, 0.15)) for _ in range(4))
    modes = [base + 1.2 * bump(l + rng.normal(0, 0.01), case["width"]) for l in case["locs"]]
    return base, modes


def draw(rng, modes, w, n, noise=0.25):
    idx = rng.choice(len(modes), size=n, p=w)
    return np.stack([modes[i] + smooth_noise(rng, noise) for i in idx]), idx


def tau(a, b):
    return kendalltau(rankdata(-a), rankdata(-b))[0]


def agreement(S, H):
    return np.array([[tau(s, h) for h in H] for s in S])


def coverage(S, H, rng):
    mean = S.mean(0)
    dev = S - mean
    null = np.stack([mean + np.roll(dev[k], rng.integers(1, T)) for k in range(len(S))])
    if np.ptp(S, axis=0).max() <= 1e-9:
        return 0.0
    return float((agreement(S, H).max(0) - agreement(null, H).max(0)).mean())


def pairwise_tau(S):
    if len(S) < 2:
        return float("nan")
    return float(np.mean([tau(S[i], S[j]) for i in range(len(S)) for j in range(i + 1, len(S))]))


def z(A):
    A = A - A.mean(1, keepdims=True)
    return A / np.maximum(A.std(1, keepdims=True), 1e-9)


def energy(S, H):
    S, H = z(S), z(H)
    d = lambda A, B: np.mean(np.linalg.norm(A[:, None] - B[None], axis=-1))
    return float(2 * d(S, H) - d(S, S) - d(H, H))


def mmd(S, H):
    S, H = z(S), z(H)
    P = np.concatenate([S, H])
    D = np.linalg.norm(P[:, None] - P[None], axis=-1)
    bw = np.median(D[D > 0])
    Kmat = np.exp(-(D ** 2) / (2 * bw ** 2))
    k = len(S)
    return float(Kmat[:k, :k].mean() + Kmat[k:, k:].mean() - 2 * Kmat[:k, k:].mean())


def mode_recall(S, modes, idx_h):
    present = set(idx_h.tolist())
    hit = {int(np.argmax([tau(s, m) for m in modes])) for s in S}
    return len(hit & present) / len(present)


def sample(rng, sampler, base, modes, case, K):
    if sampler == "faithful":
        return draw(rng, modes, case["w"], K)[0]
    if sampler == "mode dropping":
        return draw(rng, modes[:1], [1.0], K)[0]
    mean_curve = np.average(np.stack(modes), axis=0, weights=case["w"])
    if sampler == "collapsed":
        return np.stack([mean_curve + 1e-3 * smooth_noise(rng, 1.0) for _ in range(K)])
    return np.stack([base + 1.2 * bump(rng.uniform(0, 1), case["width"]) + smooth_noise(rng, 0.25)
                     for _ in range(K)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/COVERAGE_SYNTHETIC.md")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    res = {}
    for cname, case in CASES.items():
        for _ in range(a.videos):
            base, modes = make_video(rng, case)
            H, idx_h = draw(rng, modes, case["w"], U)
            hh = pairwise_tau(H)
            for sname in SAMPLERS:
                for K in KS:
                    S = sample(rng, sname, base, modes, case, K)
                    r = res.setdefault((cname, sname, K), {k: [] for k in
                                                          ("coverage", "single", "ss", "hh", "energy", "mmd", "recall")})
                    r["coverage"].append(coverage(S, H, rng))
                    r["single"].append(float(agreement(S, H).mean()))
                    r["ss"].append(pairwise_tau(S))
                    r["hh"].append(hh)
                    r["energy"].append(energy(S, H))
                    r["mmd"].append(mmd(S, H))
                    r["recall"].append(mode_recall(S, modes, idx_h))
    m = lambda v: np.nanmean(v)
    lines = ["# Synthetic validation of the coverage statistic", "",
             f"{a.videos} synthetic videos per case, T = {T} positions, U = {U} annotators; mean over videos.", "",
             "## K = 20 samples", "",
             "| annotators | sampler | coverage | single | s-s | h-h | energy | MMD | mode recall |",
             "|---|---|---|---|---|---|---|---|---|"]
    for cname in CASES:
        for sname in SAMPLERS:
            r = res[(cname, sname, 20)]
            lines.append(f"| {cname} | {sname} | {m(r['coverage']):+.3f} | {m(r['single']):.3f} | {m(r['ss']):.3f} | "
                         f"{m(r['hh']):.3f} | {m(r['energy']):.3f} | {m(r['mmd']):.3f} | {m(r['recall']):.2f} |")
    lines += ["", "## Coverage as a function of K", "",
              "| annotators | sampler | " + " | ".join(f"K={k}" for k in KS) + " |",
              "|---|---|" + "---|" * len(KS)]
    for cname in CASES:
        for sname in SAMPLERS:
            lines.append(f"| {cname} | {sname} | " +
                         " | ".join(f"{m(res[(cname, sname, k)]['coverage']):+.3f}" for k in KS) + " |")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    open(a.out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
