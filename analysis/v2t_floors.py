# Author: Milad Mirjalili - GVIS, University of León
# Project: GenSum - Unified Reproduction Study of Generative Video Summarizers
# Text floors for VideoXum V2T: caption metrics of retrieval, random and constant summaries
# and of a second human caption, with the VideoXum scorers.

import argparse
import json
import os
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videoxum", default="third_party/videoxum")
    ap.add_argument("--captions", required=True, help="ActivityNet captions dir (train.json, val_2.json)")
    ap.add_argument("--run", default="runs/vtsum_blip_tt")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    sys.path.insert(0, a.videoxum)
    from data.utils import pre_caption
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.meteor.meteor import Meteor
    from pycocoevalcap.rouge.rouge import Rouge
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer

    anno = os.path.join(a.videoxum, "dataset", "ActivityNet", "anno")
    feat_dir = os.path.join(a.videoxum, "dataset", "ActivityNet", "feat", "blip")
    test = json.load(open(os.path.join(anno, "test_videoxum.json")))
    train = json.load(open(os.path.join(anno, "train_videoxum.json")))
    val2 = json.load(open(os.path.join(a.captions, "val_2.json")))
    clean = lambda sents: pre_caption("".join(sents), 100000)

    order = np.argsort(np.array([x["duration"] for x in test]))
    idx2vid, seen = {}, set()
    for i in order:
        vid = test[i]["video_id"]
        if vid not in seen:
            idx2vid[len(seen)] = vid
            seen.add(vid)
    ref = {x["video_id"]: clean(x["tsum"]) for x in test}
    gt = json.load(open(os.path.join(a.run, "result", "gt_test.json")))["annotations"]
    bad = [g["image_id"] for g in gt if ref[idx2vid[g["image_id"]]] != g["caption"]]
    if bad:
        raise SystemExit(f"[md] FAIL: id mapping does not reproduce gt_test.json for {len(bad)}/{len(gt)} videos")
    print(f"[md] id mapping checked: {len(gt)}/{len(gt)} references identical to gt_test.json", flush=True)
    vtsum = {idx2vid[r["image_id"]]: r["caption"] for r in json.load(open(os.path.join(a.run, "result", "test.json")))}

    def mean_feat(vid):
        f = np.load(os.path.join(feat_dir, vid + ".npz"))["features"].astype(np.float32)
        m = f.mean(0)
        return m / (np.linalg.norm(m) + 1e-8)

    tr_ids = [x["video_id"] for x in train if os.path.exists(os.path.join(feat_dir, x["video_id"] + ".npz"))]
    tr_text = {x["video_id"]: clean(x["tsum"]) for x in train}
    F_tr = np.stack([mean_feat(v) for v in tr_ids])
    te_ids = [x["video_id"] for x in test]
    F_te = np.stack([mean_feat(v) for v in te_ids])
    nn = (F_te @ F_tr.T).argmax(1)
    rng = np.random.default_rng(a.seed)
    centre = tr_ids[int((F_tr @ (F_tr.mean(0) / np.linalg.norm(F_tr.mean(0)))).argmax())]
    systems = {
        "vtsum_blip": vtsum,
        "human_val2": {v: clean(val2[v]["sentences"]) for v in te_ids if v in val2},
        "nn_train": {v: tr_text[tr_ids[j]] for v, j in zip(te_ids, nn)},
        "random_train": {v: tr_text[tr_ids[int(j)]] for v, j in zip(te_ids, rng.integers(len(tr_ids), size=len(te_ids)))},
        "constant": {v: tr_text[centre] for v in te_ids},
    }
    print(f"[md] {len(te_ids)} test videos, {len(tr_ids)} training videos with features; "
          f"val_2 for {len(systems['human_val2'])}; nearest-neighbour cosine median "
          f"{np.median((F_te @ F_tr.T).max(1)):.3f}", flush=True)

    scorers = [(Bleu(4), ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4"]), (Meteor(), "METEOR"), (Rouge(), "ROUGE-L"),
               (Cider(), "CIDEr")]
    tok = PTBTokenizer()
    rows = []
    for subset, ids in (("all 4000", te_ids), ("with val_2", [v for v in te_ids if v in systems["human_val2"]])):
        gts = tok.tokenize({v: [{"caption": ref[v]}] for v in ids})
        for name, pred in systems.items():
            if not all(v in pred for v in ids):
                continue
            res = tok.tokenize({v: [{"caption": pred[v]}] for v in ids})
            out = {}
            for scorer, names in scorers:
                score, _ = scorer.compute_score(gts, res)
                if isinstance(names, list):
                    out.update(dict(zip(names, score)))
                else:
                    out[names] = score
            rows.append((subset, name, len(ids), out))
            print(f"[md] {subset:10s} {name:12s} BLEU-4 {100 * out['BLEU-4']:5.1f} METEOR {100 * out['METEOR']:5.1f} "
                  f"ROUGE-L {100 * out['ROUGE-L']:5.1f} CIDEr {100 * out['CIDEr']:5.1f}", flush=True)
    print("\n| subset | system | videos | BLEU-4 | METEOR | ROUGE-L | CIDEr |\n|---|---|---|---|---|---|---|")
    for subset, name, n, o in rows:
        print(f"| {subset} | {name} | {n} | {100 * o['BLEU-4']:.1f} | {100 * o['METEOR']:.1f} | "
              f"{100 * o['ROUGE-L']:.1f} | {100 * o['CIDEr']:.1f} |")


if __name__ == "__main__":
    main()
