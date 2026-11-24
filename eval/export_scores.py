# Author: Milad Mirjalili - GVIS, University of León
# Project: GenSum - Unified Reproduction Study of Generative Video Summarizers
# Converts the outputs of each method into the common prediction format:
# one importance score per sampled frame for every test video of a split.

import argparse
import glob
import json
import os
import re

import h5py
import numpy as np


def _clean(key):
    return key.split("/")[-1]


def read_split(fmt, src, k, dataset, epoch, pattern):
    if fmt == "sumforge":
        with np.load(os.path.join(src, f"fold{k}.npz")) as data:
            return {f[len("final__"):]: data[f].tolist() for f in data.files if f.startswith("final__")}
    if fmt == "drdsn_h5":
        with h5py.File(os.path.join(src, f"split{k}", "result.h5"), "r") as h5:
            return {key: h5[key]["score"][...].tolist() for key in h5.keys()}
    if fmt == "apostolidis_json":
        files = glob.glob(os.path.join(src, f"split{k}", f"{dataset}_*.json"))
        if not files:
            raise FileNotFoundError(f"no {dataset}_<epoch>.json under {src}/split{k}")
        by_epoch = {}
        for f in files:
            m = re.search(r"_(-?\d+)\.json$", f)
            if m and int(m.group(1)) >= 0:
                by_epoch[int(m.group(1))] = f
        if epoch == "last_finite":
            for e in sorted(by_epoch, reverse=True):
                scores = json.load(open(by_epoch[e], encoding="utf-8"))
                if all(np.all(np.isfinite(np.asarray(v, dtype=np.float64))) for v in scores.values()):
                    if e != max(by_epoch):
                        print(f"[md] split {k}: epoch {max(by_epoch)} has non-finite scores (training diverged); "
                              f"using the last finite epoch {e}")
                    return scores
            raise ValueError(f"split {k}: no epoch with finite scores under {src}/split{k}")
        e = max(by_epoch) if epoch == "last" else int(epoch)
        return json.load(open(by_epoch[e], encoding="utf-8"))
    if fmt == "generic_json":
        return json.load(open(os.path.join(src, pattern.format(k=k)), encoding="utf-8"))
    if fmt == "generic_h5":
        out = {}
        with h5py.File(os.path.join(src, pattern.format(k=k).replace(".json", ".h5")), "r") as h5:
            for key in h5.keys():
                node = h5[key]
                out[key] = (node["score"][...] if isinstance(node, h5py.Group) else node[...]).tolist()
        return out
    raise ValueError(fmt)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--format", required=True,
                   choices=["sumforge", "drdsn_h5", "apostolidis_json", "generic_json", "generic_h5"])
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--splits", required=True)
    p.add_argument("--dataset", default="", help="dataset tag used in file names (apostolidis_json)")
    p.add_argument("--epoch", default="last",
                   help="apostolidis_json: an integer, 'last', or 'last_finite' (latest epoch without NaN/inf)")
    p.add_argument("--pattern", default="split{k}.json")
    p.add_argument("--check_h5", default=None, help="verify score lengths against this h5's picks")
    args = p.parse_args()

    splits = json.load(open(args.splits, encoding="utf-8"))
    n_steps = {}
    if args.check_h5:
        with h5py.File(args.check_h5, "r") as h5:
            n_steps = {key: len(h5[key]["picks"]) for key in h5.keys()}
    os.makedirs(args.out, exist_ok=True)
    for k, split in enumerate(splits):
        raw = {_clean(key): v for key, v in read_split(args.format, args.src, k, args.dataset,
                                                       args.epoch, args.pattern).items()}
        test = [_clean(key) for key in split["test_keys"]]
        missing = [key for key in test if key not in raw]
        if missing:
            raise KeyError(f"split {k}: no scores for {missing[:5]}{'...' if len(missing) > 5 else ''}")
        preds = {key: [float(x) for x in np.ravel(raw[key])] for key in test}
        for key, s in preds.items():
            if n_steps and len(s) != n_steps[key]:
                raise ValueError(f"split {k} {key}: {len(s)} scores but {n_steps[key]} picks")
        bad = [key for key, s in preds.items() if not np.all(np.isfinite(s))]
        if bad:
            print(f"[md] WARN split{k}: non-finite scores for {len(bad)}/{len(preds)} test videos {bad[:5]}")
        json.dump(preds, open(os.path.join(args.out, f"split{k}.json"), "w"))
        print(f"[md] split{k}: {len(preds)} test videos exported")
        train_h5 = os.path.join(args.src, f"split{k}", "result_train.h5")
        if args.format == "drdsn_h5" and os.path.exists(train_h5):
            with h5py.File(train_h5, "r") as h5:
                train = {_clean(key): h5[key]["score"][...].ravel().tolist() for key in h5.keys()}
            json.dump(train, open(os.path.join(args.out, f"split{k}_train.json"), "w"))
            print(f"[md] split{k}: {len(train)} training videos exported (split{k}_train.json)")


if __name__ == "__main__":
    main()
