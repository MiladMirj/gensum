# Author: Milad Mirjalili - GVIS, University of León
# Project: GenSum - Unified Reproduction Study of Generative Video Summarizers
# Unified evaluator for SumMe and TVSum: shots, knapsack at 15%, F1, PoR, and rank correlations.
# Every method is scored with the same post-processing, so only the importance scores differ.

import argparse
import json
import os
from collections import OrderedDict

import h5py
import numpy as np
from scipy.stats import kendalltau, rankdata, spearmanr


def normalise_scores(scores, mode):
    scores = np.asarray(scores, dtype=np.float64)
    if mode == "none":
        return scores
    if mode == "minmax":
        lo, hi = scores.min(), scores.max()
        return (scores - lo) / (hi - lo) if hi > lo else np.full_like(scores, 0.5)
    if mode == "rank":
        return (rankdata(scores) - 1) / max(len(scores) - 1, 1)
    raise ValueError(mode)


def knapsack(values, weights, capacity):
    n = len(values)
    if not np.all(np.isfinite(values)):
        raise ValueError("knapsack: non-finite shot values (the caller must reject NaN/inf scores)")
    weights = [int(w) for w in weights]
    capacity = int(capacity)
    table = np.zeros((n + 1, capacity + 1), dtype=np.float64)
    for i in range(1, n + 1):
        w, v = weights[i - 1], values[i - 1]
        table[i] = table[i - 1]
        if w <= capacity:
            table[i, w:] = np.maximum(table[i - 1, w:], table[i - 1, :capacity + 1 - w] + v)
    selected, c = [], capacity
    for i in range(n, 0, -1):
        if table[i, c] != table[i - 1, c]:
            selected.append(i - 1)
            c -= weights[i - 1]
    return sorted(selected)


def upsample_scores(scores, picks, n_frames):
    frame_scores = np.zeros(n_frames, dtype=np.float64)
    picks = np.asarray(picks, dtype=int)
    bounds = np.append(picks, n_frames)
    for i in range(len(picks)):
        frame_scores[bounds[i]:bounds[i + 1]] = scores[i]
    return frame_scores


def generate_summary(scores, change_points, n_frames, picks, proportion=0.15):
    frame_scores = upsample_scores(scores, picks, n_frames)
    seg_scores, seg_lens = [], []
    for start, end in change_points:
        start, end = int(start), int(end)
        seg_lens.append(end - start + 1)
        seg_scores.append(float(frame_scores[start:end + 1].mean()))
    capacity = int(np.floor(n_frames * proportion))
    chosen = knapsack(seg_scores, seg_lens, capacity)
    summary = np.zeros(n_frames, dtype=np.int8)
    for k in chosen:
        start, end = int(change_points[k][0]), int(change_points[k][1])
        summary[start:end + 1] = 1
    return summary


def f1_against_users(machine, user_summary, mode):
    user_summary = np.asarray(user_summary)
    n = min(len(machine), user_summary.shape[1])
    machine = machine[:n].astype(np.float64)
    f_scores = []
    for user in user_summary[:, :n].astype(np.float64):
        overlap = (machine * user).sum()
        if overlap == 0:
            f_scores.append(0.0)
            continue
        precision = overlap / machine.sum()
        recall = overlap / user.sum()
        f_scores.append(2 * precision * recall / (precision + recall) * 100.0)
    return float(np.max(f_scores) if mode == "max" else np.mean(f_scores))


def load_tvsum_annotations(anno_path):
    per_video = OrderedDict()
    with open(anno_path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            vid = parts[0]
            scores = np.array([float(x) for x in parts[2].split(",")], dtype=np.float64)
            per_video.setdefault(vid, []).append(scores)
    return OrderedDict((k, np.stack(v)) for k, v in per_video.items())


def rank_correlation(pred_frame_scores, user_scores, step=15):
    taus, rhos = [], []
    n = min(len(pred_frame_scores), user_scores.shape[1])
    pred = pred_frame_scores[:n][::step]
    for user in user_scores[:, :n]:
        user = user[::step]
        taus.append(kendalltau(rankdata(-pred), rankdata(-user))[0])
        rhos.append(spearmanr(pred, user)[0])
    return float(np.nanmean(taus)), float(np.nanmean(rhos))


def summe_consensus(user_summary):
    return np.asarray(user_summary, dtype=np.float64).mean(axis=0, keepdims=True)


def tvsum_key_to_id(h5_keys, annotations):
    ids = list(annotations.keys())
    mapping = {}
    for key in h5_keys:
        idx = int(key.split("_")[-1]) - 1
        mapping[key] = ids[idx]
    return mapping


def random_f1(video, mode, rng, n_draws):
    n_steps = len(video["picks"])
    values = []
    for _ in range(n_draws):
        summary = generate_summary(rng.random(n_steps), video["change_points"],
                                   video["n_frames"], video["picks"])
        values.append(f1_against_users(summary, video["user_summary"], mode))
    return float(np.mean(values))


def evaluate(args):
    mode = "max" if args.dataset == "summe" else "avg"
    splits = json.load(open(args.splits, encoding="utf-8"))
    rng = np.random.default_rng(args.seed)

    annotations, key_to_id = None, None
    with h5py.File(args.h5, "r") as h5:
        videos = {}
        for key in h5.keys():
            g = h5[key]
            videos[key] = {
                "picks": g["picks"][...],
                "n_frames": int(np.array(g["n_frames"])),
                "change_points": g["change_points"][...],
                "user_summary": g["user_summary"][...],
            }
    if args.dataset == "tvsum" and args.anno:
        annotations = load_tvsum_annotations(args.anno)
        key_to_id = tvsum_key_to_id(videos.keys(), annotations)

    results = {"dataset": args.dataset, "f1_mode": mode, "score_norm": args.score_norm, "splits": [],
               "rank_reference": "per-annotator scores" if args.dataset == "tvsum" else "user consensus"}
    for k, split in enumerate(splits):
        pred_path = os.path.join(args.pred_dir, f"split{k}.json")
        if not os.path.exists(pred_path):
            print(f"[warn] missing {pred_path}, skipping split {k}")
            continue
        preds = json.load(open(pred_path, encoding="utf-8"))
        f1s, rand_f1s, taus, rhos, tau_s, rho_s = [], [], [], [], [], []
        n_constant = n_nonfinite = 0
        for key in split["test_keys"]:
            key = key.split("/")[-1]
            video = videos[key]
            raw = np.asarray(preds[key], dtype=np.float64)
            finite = raw.size > 0 and bool(np.all(np.isfinite(raw)))
            if not finite:
                n_nonfinite += 1
                raw = np.full(max(raw.size, 1), 0.5)
            constant = finite and np.ptp(raw) <= 1e-6 * max(1.0, float(np.abs(raw).max()))
            n_constant += int(constant)
            scores = normalise_scores(raw, args.score_norm)
            if len(scores) != len(video["picks"]):
                raise ValueError(f"{key}: {len(scores)} scores but {len(video['picks'])} picks")
            summary = generate_summary(scores, video["change_points"], video["n_frames"], video["picks"])
            f1s.append(f1_against_users(summary, video["user_summary"], mode))
            if args.dataset == "summe":
                cons = summe_consensus(video["user_summary"])[0]
                n = min(len(summary), len(cons))
                if np.ptp(summary[:n]) > 0:
                    tau_s.append(kendalltau(rankdata(-summary[:n]), rankdata(-cons[:n]))[0])
                    rho_s.append(spearmanr(summary[:n], cons[:n])[0])
                else:
                    tau_s.append(0.0)
                    rho_s.append(0.0)
            rand_f1s.append(random_f1(video, mode, rng, args.random_draws))
            if annotations is not None or args.dataset == "summe":
                if constant or not finite:
                    tau, rho = 0.0, 0.0
                else:
                    frame_scores = upsample_scores(scores, video["picks"], video["n_frames"])
                    ref = (annotations[key_to_id[key]] if args.dataset == "tvsum"
                           else summe_consensus(video["user_summary"]))
                    tau, rho = rank_correlation(frame_scores, ref)
                taus.append(tau)
                rhos.append(rho)
        if n_constant:
            print(f"[warn] split {k}: {n_constant}/{len(split['test_keys'])} test videos have CONSTANT predictions "
                  f"(tau = rho = 0 for them; F1 then only measures the knapsack's tie-breaking)")
        if n_nonfinite:
            print(f"[warn] split {k}: {n_nonfinite}/{len(split['test_keys'])} test videos have NON-FINITE predictions "
                  f"(NaN/inf: scored as constant, tau = rho = 0)")
        entry = {
            "split": k,
            "f1": float(np.mean(f1s)),
            "f1_random": float(np.mean(rand_f1s)),
            "por": float(np.mean(f1s) / np.mean(rand_f1s) * 100.0),
            "n_test": len(split["test_keys"]),
            "n_constant": n_constant,
            "n_nonfinite": n_nonfinite,
        }
        if taus:
            entry.update({"kendall_tau": float(np.mean(taus)), "spearman_rho": float(np.mean(rhos))})
        if tau_s:
            entry.update({"kendall_tau_summary": float(np.nanmean(tau_s)), "spearman_rho_summary": float(np.nanmean(rho_s))})
        results["splits"].append(entry)
        print(json.dumps(entry))

    for metric in ["f1", "f1_random", "por", "kendall_tau", "spearman_rho", "kendall_tau_summary", "spearman_rho_summary"]:
        values = [s[metric] for s in results["splits"] if metric in s]
        if values:
            results[f"mean_{metric}"] = float(np.mean(values))
            results[f"std_{metric}"] = float(np.std(values))
    results["n_constant"] = int(sum(s["n_constant"] for s in results["splits"]))
    results["n_nonfinite"] = int(sum(s["n_nonfinite"] for s in results["splits"]))
    results["n_test"] = int(sum(s["n_test"] for s in results["splits"]))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(results, open(args.out, "w", encoding="utf-8"), indent=2)
    print(json.dumps({k: v for k, v in results.items() if k.startswith("mean_")}, indent=2))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--h5", required=True, help="eccv16_dataset_{summe,tvsum}_google_pool5.h5")
    parser.add_argument("--splits", required=True, help="JSON list of {train_keys, test_keys}")
    parser.add_argument("--pred_dir", required=True, help="directory with split{K}.json predictions")
    parser.add_argument("--dataset", required=True, choices=["summe", "tvsum"])
    parser.add_argument("--anno", default=None, help="TVSum ydata-anno.tsv (for tau/rho)")
    parser.add_argument("--random_draws", type=int, default=20, help="random summaries per video for PoR")
    parser.add_argument("--score_norm", default="minmax", choices=["minmax", "none", "rank"],
                        help="per-video score normalisation before the knapsack (declared protocol axis)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None)
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
