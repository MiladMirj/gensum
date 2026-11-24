# Author: Milad Mirjalili - GVIS, University of León
# Project: GenSum - Unified Reproduction Study of Generative Video Summarizers
# Draws K independent reverse-diffusion samples per test video from trained checkpoints of
# the DDPM reimplementation, for the distributional analysis.

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ddpm_scores import ScoreDDPM, ScoreDenoiser, from_signed, load_videos


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--h5", required=True)
    p.add_argument("--splits", required=True)
    p.add_argument("--dataset", required=True, choices=["summe", "tvsum"])
    p.add_argument("--anno", default=None)
    p.add_argument("--ckpt_dir", required=True, help="the --out_dir of ddpm_scores.py (holds split{K}_best.pt)")
    p.add_argument("--ckpt_name", default="split{k}_best.pt",
                   help="checkpoint file in --ckpt_dir; split{k}_last.pt for the last-epoch rule (4 Nov)")
    p.add_argument("--init_dir", default=None, help="DR-DSN scores of the same seed; omit for the no-init model")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--K", type=int, default=20)
    p.add_argument("--t0", type=int, default=200)
    p.add_argument("--T", type=int, default=1000)
    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--seed", type=int, default=1000, help="sampling seed (independent of the training seed)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    device = torch.device(a.device)
    videos = load_videos(a.h5, a.dataset, a.anno)
    splits = json.load(open(a.splits, encoding="utf-8"))
    os.makedirs(a.out_dir, exist_ok=True)
    ddpm = ScoreDDPM(a.T, device=device)
    gen = torch.Generator(device=device).manual_seed(a.seed)
    for k, split in enumerate(splits):
        ckpt = os.path.join(a.ckpt_dir, a.ckpt_name.format(k=k))
        if not os.path.exists(ckpt):
            print(f"[warn] no checkpoint {ckpt}: split {k} skipped")
            continue
        test_keys = [t.split("/")[-1] for t in split["test_keys"]]
        feat_dim = videos[test_keys[0]]["features"].shape[1]
        model = ScoreDenoiser(feat_dim, a.d_model, a.heads, a.layers).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device))
        model.eval()
        init = json.load(open(os.path.join(a.init_dir, f"split{k}.json"), encoding="utf-8")) if a.init_dir else None
        t_start = a.t0 - 1 if init is not None else a.T - 1
        out = {}
        for key in test_keys:
            feats = torch.as_tensor(videos[key]["features"], dtype=torch.float32, device=device)[None]
            n = feats.shape[1]
            if init is not None:
                x_u = torch.as_tensor(np.asarray(init[key], dtype=np.float32), device=device)[None]
                x_start = ((x_u - x_u.min()) / (x_u.max() - x_u.min() + 1e-8) * 2 - 1).repeat(a.K, 1)
            else:
                x_start = torch.randn(a.K, n, device=device, generator=gen)
            x = ddpm.p_sample_loop(model, x_start, t_start, feats.expand(a.K, -1, -1), generator=gen)
            out[key] = from_signed(x).clamp(0, 1).cpu().numpy().astype(np.float32)
        np.savez_compressed(os.path.join(a.out_dir, f"split{k}_samples.npz"), **out)
        print(f"[md] ddpm samples split{k}: {len(out)} videos x K={a.K} -> {a.out_dir}", flush=True)


if __name__ == "__main__":
    main()
