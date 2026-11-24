# Author: Milad Mirjalili - GVIS, University of León
# Project: GenSum - Unified Reproduction Study of Generative Video Summarizers
# AC-SUM-GAN scored at the epoch chosen by the rule of its released code, which reads
# the training logs only.

import argparse
import glob
import json
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "eval"))
from export_scores import read_split


def read_scalars(log_dir):
    from tensorboardX.proto import event_pb2
    out = {}
    for path in sorted(glob.glob(os.path.join(log_dir, "events.out.tfevents.*"))):
        with open(path, "rb") as f:
            while True:
                head = f.read(12)
                if len(head) < 12:
                    break
                n = struct.unpack("<Q", head[:8])[0]
                data = f.read(n)
                f.read(4)
                ev = event_pb2.Event()
                ev.ParseFromString(data)
                for v in ev.summary.value:
                    out.setdefault(v.tag, {})[ev.step] = v.simple_value
    return out


def released_epoch(actor, reward):
    a = np.abs(np.asarray(actor, dtype=np.float64))
    r = np.asarray(reward, dtype=np.float64)
    product = (1 - a / a.max()) * (r / r.max())
    return int(np.argmax(product))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=".")
    a = ap.parse_args()
    rows = []
    for ds, DS in (("tvsum", "TVSum"), ("summe", "SumMe")):
        for seed_dir in sorted(glob.glob(os.path.join(a.repo, "runs", "ac_sum_gan", ds, "seed*"))):
            seed = os.path.basename(seed_dir)
            out_dir = os.path.join(a.repo, "preds", "ac_sum_gan_trainsel", ds, seed)
            os.makedirs(out_dir, exist_ok=True)
            for k in range(5):
                sc = read_scalars(os.path.join(seed_dir, DS, "logs", f"split{k}"))
                if "actor_loss_epoch" not in sc or "reward_epoch" not in sc:
                    raise SystemExit(f"no actor_loss_epoch/reward_epoch in {seed_dir}/{DS}/logs/split{k}")
                steps = sorted(sc["actor_loss_epoch"])
                ep = released_epoch([sc["actor_loss_epoch"][s] for s in steps], [sc["reward_epoch"][s] for s in steps])
                ep = steps[ep]
                preds = read_split("apostolidis_json", os.path.join(seed_dir, DS, "results"), k, DS, ep, None)
                preds = {key.split('/')[-1]: v for key, v in preds.items()}
                json.dump(preds, open(os.path.join(out_dir, f"split{k}.json"), "w"))
                rows.append((ds, seed, k, ep, len(steps)))
    print("| dataset | seed | split | epoch chosen on the training logs | epochs logged |")
    print("|---|---|---|---|---|")
    for r in rows:
        print(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} |")
    eps = [r[3] for r in rows]
    print(f"\n[md] ac_sum_gan_trainsel: {len(rows)} splits exported; chosen epochs: median {np.median(eps):.0f}, "
          f"range {min(eps)}-{max(eps)}")


if __name__ == "__main__":
    main()
