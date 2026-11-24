# Author: Milad Mirjalili - GVIS, University of León
# Project: GenSum - Unified Reproduction Study of Generative Video Summarizers
# Reimplementation of the DDPM video summarizer of Shang et al. (AAAI 2025), which has no
# released code: training, validation and test-score export.

import argparse
import json
import math
import os
import sys

import h5py
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "eval"))
from unified_eval import f1_against_users, generate_summary, load_tvsum_annotations, tvsum_key_to_id


def sinusoidal(positions, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=positions.device) / half)
    args = positions.float()[..., None] * freqs
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ScoreDenoiser(nn.Module):

    def __init__(self, feat_dim=1024, d_model=256, n_heads=4, n_layers=4, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.score_in = nn.Linear(1, d_model)
        self.feat_in = nn.Sequential(nn.Linear(feat_dim, d_model), nn.LayerNorm(d_model))
        self.time_mlp = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        layer = nn.TransformerDecoderLayer(d_model, n_heads, 4 * d_model, dropout, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, n_layers)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))

    def forward(self, x_t, t, feats):
        n = x_t.shape[1]
        pos = sinusoidal(torch.arange(n, device=x_t.device), self.d_model)[None]
        temb = self.time_mlp(sinusoidal(t, self.d_model))[:, None]
        queries = self.score_in(x_t[..., None]) + pos + temb
        memory = self.feat_in(feats) + pos
        return self.head(self.decoder(queries, memory)).squeeze(-1)


class ScoreDDPM:
    def __init__(self, n_steps=1000, beta_start=1e-4, beta_end=0.02, device="cpu"):
        self.betas = torch.linspace(beta_start, beta_end, n_steps, device=device)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, 0)

    def q_sample(self, x0, t, noise):
        ab = self.alpha_bars[t][:, None]
        return ab.sqrt() * x0 + (1 - ab).sqrt() * noise

    @torch.no_grad()
    def p_sample_loop(self, model, x_start, t_start, feats, generator=None):
        x = x_start
        for t in range(t_start, -1, -1):
            tt = torch.full((x.shape[0],), t, device=x.device, dtype=torch.long)
            eps = model(x, tt, feats)
            alpha, ab, beta = self.alphas[t], self.alpha_bars[t], self.betas[t]
            mean = (x - beta / (1 - ab).sqrt() * eps) / alpha.sqrt()
            if t > 0:
                var = beta * (1 - self.alpha_bars[t - 1]) / (1 - ab)
                x = mean + var.sqrt() * torch.randn(x.shape, device=x.device, generator=generator)
            else:
                x = mean
        return x


def load_videos(h5_path, dataset, anno_path):
    videos = {}
    with h5py.File(h5_path, "r") as h5:
        for key in h5.keys():
            g = h5[key]
            videos[key] = {k: g[k][...] for k in ["features", "picks", "change_points", "user_summary", "gtscore"]}
            videos[key]["n_frames"] = int(np.array(g["n_frames"]))
    annotations = load_tvsum_annotations(anno_path) if (dataset == "tvsum" and anno_path) else None
    key_to_id = tvsum_key_to_id(videos.keys(), annotations) if annotations is not None else None
    for key, v in videos.items():
        picks = np.minimum(v["picks"].astype(int), v["n_frames"] - 1)
        if annotations is not None:
            raw = annotations[key_to_id[key]]
            raw = raw[:, np.minimum(picks, raw.shape[1] - 1)]
            targets = (raw - 1.0) / 4.0
        else:
            targets = v["user_summary"][:, np.minimum(picks, v["user_summary"].shape[1] - 1)].astype(np.float32)
        v["targets"] = targets.astype(np.float32)
    return videos


def to_signed(x):
    return 2.0 * x - 1.0


def from_signed(x):
    return (x + 1.0) / 2.0


def f1_on(keys, videos, predict_fn, mode):
    values = []
    for key in keys:
        v = videos[key]
        summary = generate_summary(predict_fn(key), v["change_points"], v["n_frames"], v["picks"])
        values.append(f1_against_users(summary, v["user_summary"], mode))
    return float(np.mean(values))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--h5", required=True)
    p.add_argument("--splits", required=True)
    p.add_argument("--dataset", required=True, choices=["summe", "tvsum"])
    p.add_argument("--anno", default=None, help="TVSum ydata-anno.tsv (per-annotator targets)")
    p.add_argument("--init_dir", default=None, help="unsupervised scores split{K}.json (DR-DSN); omit = pure noise")
    p.add_argument("--init_mode", default="direct", choices=["direct", "noised"],
                   help="direct: x_{t0} = init scores (paper); noised: x_{t0} ~ q(x_{t0} | init)")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--split", type=int, required=True)
    p.add_argument("--t0", type=int, default=200, help="max noise step (paper: 200 of 1000)")
    p.add_argument("--T", type=int, default=1000)
    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--val_frac", type=float, default=0.1)
    p.add_argument("--val_splits", default=None, help="configs/splits/<ds>_val_splits.json (fixed carve-out)")
    p.add_argument("--eval_every", type=int, default=10)
    p.add_argument("--n_samples", type=int, default=5, help="denoising samples averaged at test time")
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--no_val", action="store_true",
                   help="last-epoch rule (4 Nov): train on the whole training set, no validation, keep the last epoch")
    p.add_argument("--snap_every", type=int, default=0,
                   help="with --no_val: keep a snapshot every N epochs (and the untrained one) and score the test "
                        "videos with each AFTER training, as a diagnostic (traj/split{K}_ep{N}.json); never selected")
    p.add_argument("--capture_dir", default=None,
                   help="with --no_val (survey, 5 Nov; configs/RULES.md): keep a CPU copy of the network after each of the "
                        "last --capture_last epochs and, AFTER training, write each copy's test prediction (the mean of "
                        "--n_samples samples, as the result) to <dir>/split{K}/ep{EEE}.json, EEE = epoch - 1")
    p.add_argument("--capture_last", type=int, default=60,
                   help="epochs captured; older epochs carry 0.9**60 = 0.18%% of the prediction-EMA weight")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    mode = "max" if args.dataset == "summe" else "avg"
    videos = load_videos(args.h5, args.dataset, args.anno)
    split = json.load(open(args.splits, encoding="utf-8"))[args.split]
    train_keys = [k.split("/")[-1] for k in split["train_keys"]]
    test_keys = [k.split("/")[-1] for k in split["test_keys"]]
    if args.no_val:
        val_keys = []
    elif args.val_splits:
        vs = json.load(open(args.val_splits, encoding="utf-8"))[args.split]
        val_keys = list(vs["val"])
        train_keys = [k for k in train_keys if k not in set(val_keys)]
    else:
        rng.shuffle(train_keys)
        n_val = max(1, int(round(args.val_frac * len(train_keys))))
        val_keys, train_keys = train_keys[:n_val], train_keys[n_val:]

    init_scores = None
    if args.init_dir:
        init_scores = json.load(open(os.path.join(args.init_dir, f"split{args.split}.json"), encoding="utf-8"))
        train_init = os.path.join(args.init_dir, f"split{args.split}_train.json")
        if os.path.exists(train_init):
            init_scores.update(json.load(open(train_init, encoding="utf-8")))
        missing = [k for k in val_keys + test_keys if k not in init_scores]
        if missing:
            raise SystemExit(f"no initial scores for {missing[:5]}: re-run dr_dsn (it writes split{{K}}_train.json)")
    t_start = args.t0 - 1 if init_scores is not None else args.T - 1

    device = torch.device(args.device)
    feat_dim = videos[train_keys[0]]["features"].shape[1]
    model = ScoreDenoiser(feat_dim, args.d_model, args.heads, args.layers).to(device)
    ddpm = ScoreDDPM(args.T, device=device)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    max_train_t = args.t0 if init_scores is not None else args.T

    def feats_of(key):
        return torch.as_tensor(videos[key]["features"], dtype=torch.float32, device=device)[None]

    def predict(key, n_samples=1):
        feats = feats_of(key)
        n = feats.shape[1]
        samples = []
        for _ in range(n_samples):
            if init_scores is not None:
                x_u = torch.as_tensor(np.asarray(init_scores[key], dtype=np.float32), device=device)[None]
                x_u = (x_u - x_u.min()) / (x_u.max() - x_u.min() + 1e-8) * 2 - 1
                if args.init_mode == "noised":
                    t = torch.full((1,), t_start, device=device, dtype=torch.long)
                    x_u = ddpm.q_sample(x_u, t, torch.randn_like(x_u))
                x_start = x_u
            else:
                x_start = torch.randn(1, n, device=device)
            samples.append(from_signed(ddpm.p_sample_loop(model, x_start, t_start, feats)).clamp(0, 1)[0].cpu().numpy())
        samples = np.stack(samples)
        return samples.mean(0), samples.std(0)

    best_val, best_state = -1.0, None
    snaps = {}
    if args.no_val and args.snap_every:
        snaps[0] = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
    trainlog = {"loss": []}
    caps = {}
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for key in rng.permutation(train_keys):
            v = videos[key]
            target = v["targets"][rng.integers(len(v["targets"]))]
            x0 = to_signed(torch.as_tensor(target, device=device)[None])
            t = torch.randint(0, max_train_t, (1,), device=device)
            noise = torch.randn_like(x0)
            loss = ((model(ddpm.q_sample(x0, t, noise), t, feats_of(key)) - noise) ** 2).mean()
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            losses.append(loss.item())
        trainlog["loss"].append(float(np.mean(losses)))
        if args.no_val and args.snap_every and (epoch % args.snap_every == 0 or epoch == args.epochs):
            snaps[epoch] = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        if args.no_val and args.capture_dir and epoch > args.epochs - args.capture_last:
            caps[epoch] = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        if not args.no_val and (epoch % args.eval_every == 0 or epoch == args.epochs):
            model.eval()
            val_f1 = f1_on(val_keys, videos, lambda k: predict(k)[0], mode)
            print(f"epoch {epoch} loss {np.mean(losses):.4f} val_f1 {val_f1:.2f}", flush=True)
            if val_f1 > best_val:
                best_val = val_f1
                best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}

    os.makedirs(args.out_dir, exist_ok=True)
    last_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
    json.dump(trainlog, open(os.path.join(args.out_dir, f"split{args.split}_trainlog.json"), "w"))
    if args.no_val:
        torch.save(last_state, os.path.join(args.out_dir, f"split{args.split}_last.pt"))
        best_state = last_state
    states = [("", best_state)] if args.no_val else [("", best_state), ("_last", last_state)]
    for tag, state in states:
        model.load_state_dict(state)
        model.eval()
        preds, stds = {}, {}
        for key in test_keys:
            mean, std = predict(key, args.n_samples)
            preds[key], stds[key] = mean.tolist(), std.tolist()
        json.dump(preds, open(os.path.join(args.out_dir, f"split{args.split}{tag}.json"), "w"))
        json.dump(stds, open(os.path.join(args.out_dir, f"split{args.split}{tag}_std.json"), "w"))
    if args.no_val:
        tdir = os.path.join(args.out_dir, "traj")
        os.makedirs(tdir, exist_ok=True)
        for ep, state in sorted(snaps.items()):
            model.load_state_dict(state)
            model.eval()
            preds = {key: predict(key, 1)[0].tolist() for key in test_keys}
            json.dump(preds, open(os.path.join(tdir, f"split{args.split}_ep{ep:03d}.json"), "w"))
        print(f"last epoch kept (no validation); predictions written to {args.out_dir}")
        if args.capture_dir:
            cdir = os.path.join(args.capture_dir, f"split{args.split}")
            os.makedirs(cdir, exist_ok=True)
            for ep, state in sorted(caps.items()):
                model.load_state_dict(state)
                model.eval()
                preds = {key: predict(key, args.n_samples)[0].tolist() for key in test_keys}
                json.dump(preds, open(os.path.join(cdir, f"ep{ep - 1:03d}.json"), "w"))
            print(f"[md] captured epochs {min(caps) - 1}-{max(caps) - 1} -> {cdir}")
        return
    torch.save(best_state, os.path.join(args.out_dir, f"split{args.split}_best.pt"))
    print(f"best val F1 {best_val:.2f}; predictions written to {args.out_dir}")


if __name__ == "__main__":
    main()
