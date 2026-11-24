# Author: Milad Mirjalili - GVIS, University of León
# Project: GenSum - Unified Reproduction Study of Generative Video Summarizers
# Exports the direct LLM ratings written by generate_embeddings.py (merge step) as predictions,
# one file per canonical split: preds/llm_direct/<dataset>/seed0/split{K}.json.

import json
import os
import sys

ds = sys.argv[1]
scores = json.load(open(f"runs/llmvs_embed/{ds}/llm_direct_scores.json"))
splits = json.load(open(f"configs/splits/{ds}_splits.json"))
out = f"preds/llm_direct/{ds}/seed0"
os.makedirs(out, exist_ok=True)
for k, s in enumerate(splits):
    keys = [t.split("/")[-1] for t in s["test_keys"]]
    json.dump({v: [max(x, 0) / 10.0 for x in scores[v]] for v in keys}, open(f"{out}/split{k}.json", "w"))
print(f"[md] llm_direct {ds}: exported {len(splits)} splits")
