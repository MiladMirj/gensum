# Author: Milad Mirjalili - GVIS, University of León
# Project: GenSum - Unified Reproduction Study of Generative Video Summarizers
# Links the datasets into the paths each third-party repository expects and writes the
# validation carve-outs used for checkpoint selection.

import argparse
import json
import os
import random
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TP = os.path.join(ROOT, "third_party")
H5 = {"summe": "sumMe/eccv16_dataset_summe_google_pool5.h5", "tvsum": "tvsum/data/eccv16_dataset_tvsum_google_pool5.h5"}
ANNO = "tvsum/data/ydata-tvsum50-anno.tsv"


def link(src, dst):
    if not os.path.exists(src):
        raise SystemExit(f"missing source {src}")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.lexists(dst):
        os.remove(dst)
    try:
        os.symlink(os.path.abspath(src), dst)
    except OSError:
        shutil.copyfile(src, dst)
    print(f"  {dst} -> {src}")


def val_splits(ds):
    splits = json.load(open(os.path.join(ROOT, "configs", "splits", f"{ds}_splits.json")))
    rng = random.Random(0)
    out = []
    for s in splits:
        train = [k.split("/")[-1] for k in s["train_keys"]]
        rng.shuffle(train)
        n_val = max(1, round(0.1 * len(train)))
        out.append({"train": sorted(train[n_val:], key=lambda k: int(k.split("_")[-1])),
                    "val": sorted(train[:n_val], key=lambda k: int(k.split("_")[-1])),
                    "test": [k.split("/")[-1] for k in s["test_keys"]]})
    path = os.path.join(ROOT, "configs", "splits", f"{ds}_val_splits.json")
    json.dump(out, open(path, "w"), indent=1)
    print(f"  {path}: val sizes {[len(x['val']) for x in out]}")
    return path


def full_splits(ds, val_path):
    canon = json.load(open(os.path.join(ROOT, "configs", "splits", f"{ds}_splits.json")))
    out = []
    for s, c in zip(json.load(open(val_path)), canon):
        train = sorted(s["train"] + s["val"], key=lambda k: int(k.split("_")[-1]))
        assert sorted(train) == sorted(k.split("/")[-1] for k in c["train_keys"]), "carve-out does not match the split"
        out.append({"train": train, "val": list(s["val"]), "test": list(s["test"])})
    path = os.path.join(ROOT, "configs", "splits", f"{ds}_full_splits.json")
    json.dump(out, open(path, "w"), indent=1)
    print(f"  {path}: train sizes {[len(x['train']) for x in out]}")
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", required=True)
    a = p.parse_args()
    D = a.data_root
    vs = {ds: val_splits(ds) for ds in ("summe", "tvsum")}
    fs = {ds: full_splits(ds, vs[ds]) for ds in ("summe", "tvsum")}
    if os.path.isdir(os.path.join(TP, "SummDiff")):
        for ds in ("summe", "tvsum"):
            link(os.path.join(D, H5[ds]), os.path.join(TP, "SummDiff", "dataset", ds, os.path.basename(H5[ds])))
            link(vs[ds], os.path.join(TP, "SummDiff", "dataset", f"{ds}_val_splits.json"))
        link(os.path.join(D, ANNO), os.path.join(TP, "SummDiff", "dataset", "ydata-anno.tsv"))
    if os.path.isdir(os.path.join(TP, "LLMVS")):
        link(os.path.join(D, H5["summe"]), os.path.join(TP, "LLMVS", "SumMe", os.path.basename(H5["summe"])))
        link(os.path.join(D, H5["tvsum"]), os.path.join(TP, "LLMVS", "TVSum", os.path.basename(H5["tvsum"])))
        link(os.path.join(D, ANNO), os.path.join(TP, "LLMVS", "TVSum", "ydata-tvsum50-anno.tsv"))
        for ds in ("summe", "tvsum"):
            link(os.path.join(ROOT, "configs", "splits", f"{ds}_splits.json"),
                 os.path.join(TP, "LLMVS", "dataset", f"{ds}_splits.json"))
    print("[data-links] done")
