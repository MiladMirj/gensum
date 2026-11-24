# Author: Milad Mirjalili - GVIS, University of León
# Project: GenSum - Unified Reproduction Study of Generative Video Summarizers
# Diagnostics of the DDPM reimplementation: training curves and whether its predictions
# depend on the video.

import argparse
import json
import os
import sys

import numpy as np
import torch
from scipy.stats import kendalltau, rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "baselines", "ddpm_shang"))
sys.path.insert(0, os.path.join(HERE, "..", "eval"))
from ddpm_scores import ScoreDDPM, ScoreDenoiser, from_signed, load_videos, to_signed
from unified_eval import load_tvsum_annotations, tvsum_key_to_id, upsample_scores


def tau_vs_annotators(scores, v, users):
    n = min(v["n_frames"], users.shape[1])
    pred = upsample_scores(scores, v["picks"], v["n_frames"])[:n][::15]
    if np.ptp(pred) <= 1e-9:
        return 0.0
    r = rankdata(-pred)
    return float(np.nanmean([kendalltau(r, rankdata(-u[:n][::15]))[0] for u in users]))


def signed_minmax(x):
    return (x - x.min()) / (x.max() - x.min() + 1e-8) * 2 - 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--repo", default=os.path.join(HERE, ".."))
    ap.add_argument("--split", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--eval_every", type=int, default=25)
    ap.add_argument("--t0", type=int, default=200)
    ap.add_argument("--init_dir", default=None, help="DR-DSN scores (split{K}.json); omit = pure noise")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    anno_path = os.path.join(a.data_root, "tvsum/data/ydata-tvsum50-anno.tsv")
    videos = load_videos(os.path.join(a.data_root, "tvsum/data/eccv16_dataset_tvsum_google_pool5.h5"), "tvsum", anno_path)
    anno = load_tvsum_annotations(anno_path)
    k2i = tvsum_key_to_id(videos.keys(), anno)
    split = json.load(open(os.path.join(a.repo, "configs/splits/tvsum_splits.json")))[a.split]
    vs = json.load(open(os.path.join(a.repo, "configs/splits/tvsum_val_splits.json")))[a.split]
    test = [k.split("/")[-1] for k in split["test_keys"]]
    train = [k.split("/")[-1] for k in split["train_keys"] if k.split("/")[-1] not in set(vs["val"])]
    probe = train[:8]
    init = json.load(open(os.path.join(a.init_dir, f"split{a.split}.json"))) if a.init_dir else None
    T = 1000
    t_start = a.t0 - 1 if init is not None else T - 1
    max_t = a.t0 if init is not None else T
    model = ScoreDenoiser(videos[train[0]]["features"].shape[1]).to(dev)
    ddpm = ScoreDDPM(T, device=dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

    def feats(k, perm=None):
        f = videos[k]["features"] if perm is None else videos[k]["features"][perm]
        return torch.as_tensor(f, dtype=torch.float32, device=dev)[None]

    def gt_start(k, g):
        x0 = torch.as_tensor(signed_minmax(videos[k]["gtscore"].astype(np.float32)), device=dev)[None]
        t = torch.full((1,), t_start, device=dev, dtype=torch.long)
        return ddpm.q_sample(x0, t, torch.randn(x0.shape, device=dev, generator=g))

    def real_start(k, g):
        if init is not None:
            return torch.as_tensor(signed_minmax(np.asarray(init[k], dtype=np.float32)), device=dev)[None]
        return torch.randn(1, len(videos[k]["picks"]), device=dev, generator=g)

    @torch.no_grad()
    def run(k, x, perm=None, seed=0):
        g = torch.Generator(device=dev).manual_seed(seed)
        return from_signed(ddpm.p_sample_loop(model, x, t_start, feats(k, perm), generator=g)).clamp(0, 1)[0].cpu().numpy()

    def tau(k, s):
        return tau_vs_annotators(s, videos[k], anno[k2i[k]])

    def evaluate():
        model.eval()
        g = torch.Generator(device=dev).manual_seed(123)
        fit = np.mean([tau(k, run(k, gt_start(k, g))) for k in probe])
        test_gt = np.mean([tau(k, run(k, gt_start(k, g))) for k in test])
        test_real = np.mean([tau(k, run(k, real_start(k, g))) for k in test])
        dep = []
        for k in test[:5]:
            x = real_start(k, g)
            perm = np.random.default_rng(7).permutation(len(videos[k]["picks"]))
            dep.append(1 - kendalltau(run(k, x), run(k, x, perm))[0])
        return fit, test_gt, test_real, float(np.mean(dep))

    print(f"variant: {'warm start from ' + a.init_dir if init is not None else 'no warm start (full chain)'}; "
          f"split {a.split}; {len(train)} training videos; start step {t_start}")
    print("| epoch | loss | grad (all / features) | fit | test/GT | test | feat. dep. |")
    print("|---|---|---|---|---|---|---|")
    fit, tg, tr, dep = evaluate()
    print(f"| 0 | -- | -- | {fit:+.3f} | {tg:+.3f} | {tr:+.3f} | {dep:.3f} |", flush=True)
    for ep in range(1, a.epochs + 1):
        model.train()
        losses, g_all, g_feat = [], [], []
        for k in rng.permutation(train):
            v = videos[k]
            x0 = to_signed(torch.as_tensor(v["targets"][rng.integers(len(v["targets"]))], device=dev)[None])
            t = torch.randint(0, max_t, (1,), device=dev)
            noise = torch.randn_like(x0)
            loss = ((model(ddpm.q_sample(x0, t, noise), t, feats(k)) - noise) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            g_feat.append(float(torch.sqrt(sum(p.grad.norm() ** 2 for p in model.feat_in.parameters()))))
            g_all.append(float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)))
            opt.step()
            losses.append(loss.item())
        if ep % a.eval_every == 0 or ep == a.epochs:
            fit, tg, tr, dep = evaluate()
            print(f"| {ep} | {np.mean(losses):.4f} | {np.mean(g_all):.3f} / {np.mean(g_feat):.3f} | "
                  f"{fit:+.3f} | {tg:+.3f} | {tr:+.3f} | {dep:.3f} |", flush=True)


if __name__ == "__main__":
    main()
