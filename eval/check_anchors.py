# Author: Milad Mirjalili - GVIS, University of León
# Project: GenSum - Unified Reproduction Study of Generative Video Summarizers
# Gate check: the unified evaluator must reproduce the oracle F1 anchors of TVSum and SumMe
# before any model is trained or scored.

import argparse
import json
import os
import sys
import tempfile
from argparse import Namespace

import h5py

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unified_eval import evaluate

ANCHORS = [("tvsum", "minmax", 62.5394), ("tvsum", "none", 63.6531), ("summe", "minmax", 64.2493)]
H5 = {"tvsum": "tvsum/data/eccv16_dataset_tvsum_google_pool5.h5",
      "summe": "sumMe/eccv16_dataset_summe_google_pool5.h5"}
N_TEST = {"tvsum": 10, "summe": 5}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", required=True)
    p.add_argument("--repo", default=".")
    p.add_argument("--tol", type=float, default=0.01)
    args = p.parse_args()
    ok = True
    for ds in ("tvsum", "summe"):
        splits = json.load(open(os.path.join(args.repo, "configs", "splits", f"{ds}_splits.json")))
        shape_ok = len(splits) == 5 and all(len(s["test_keys"]) == N_TEST[ds] for s in splits)
        print(f"[md] splits {ds}: {'OK' if shape_ok else 'MISMATCH'}")
        ok &= shape_ok
    with tempfile.TemporaryDirectory() as tmp:
        for ds, norm, expected in ANCHORS:
            path = os.path.join(args.data_root, H5[ds])
            with h5py.File(path, "r") as h5:
                keys = list(h5.keys())
                preds = {k: h5[k]["gtscore"][...].tolist() for k in keys}
            pred_dir = os.path.join(tmp, ds)
            os.makedirs(pred_dir, exist_ok=True)
            json.dump(preds, open(os.path.join(pred_dir, "split0.json"), "w"))
            split_file = os.path.join(tmp, f"{ds}_all.json")
            json.dump([{"train_keys": [], "test_keys": keys}], open(split_file, "w"))
            res = evaluate(Namespace(h5=path, splits=split_file, pred_dir=pred_dir, dataset=ds, anno=None,
                                     random_draws=1, seed=0, score_norm=norm, out=None))
            got = res["mean_f1"]
            good = abs(got - expected) <= args.tol
            ok &= good
            print(f"[md] anchor {ds} oracle {norm}: {got:.4f} (expected {expected}) {'OK' if good else 'MISMATCH'}")
    print("[md] GATE " + ("PASS" if ok else "FAIL"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
