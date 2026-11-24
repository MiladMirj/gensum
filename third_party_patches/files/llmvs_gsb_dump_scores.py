# Author: Milad Mirjalili - GVIS, University of León
# Project: GenSum - Unified Reproduction Study of Generative Video Summarizers
# Added to the LLMVS repository: scores the test videos of one split with one checkpoint
# and writes the frame scores as JSON.

import argparse
import json
import os

import torch
from torch.utils.data import DataLoader

from networks.model import LLMVS
from utils.configs import Config

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=["summe", "tvsum"])
    p.add_argument("--split_idx", type=int, required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--pt_path", required=True)
    p.add_argument("--reduced_dim", type=int, default=2048)
    p.add_argument("--num_heads", type=int, default=2)
    p.add_argument("--num_layers", type=int, default=3)
    a = p.parse_args()

    config = Config(model="gsb_dump", dataset=a.dataset, split_idx=a.split_idx, epochs=0, lr=0.0,
                    reduced_dim=a.reduced_dim, num_heads=a.num_heads, num_layers=a.num_layers,
                    tag=f"split{a.split_idx}", pt_path=a.pt_path)
    if a.dataset == "summe":
        from utils.summe_dataset import SumMeLLaMADataset as DS, ValBatchCollator
    else:
        from utils.tvsum_dataset import TVSumLLaMADataset as DS, ValBatchCollator
    loader = DataLoader(DS(mode="test", split_idx=a.split_idx, llama_embedding=a.pt_path),
                        batch_size=1, shuffle=False, num_workers=2, collate_fn=ValBatchCollator())

    model = LLMVS.load_from_checkpoint(a.ckpt, config=config).to(config.device).eval()
    out = {}
    on_gpu = str(config.device).startswith("cuda")
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=on_gpu):
        for batch in loader:
            x1 = batch["llama_embedding_userprompt"].squeeze(0).to(config.device)
            x2 = batch["llama_embedding_generation"].squeeze(0).to(config.device)
            x = torch.cat((x1, x2), dim=1)
            if not on_gpu:
                x = x.float()
            score = model(x, mask=batch["mask"].to(config.device)).squeeze(1).clamp(0.0, 1.0)
            out[str(batch["video_name"][0])] = score.float().cpu().reshape(-1).tolist()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"))
    print(f"[md] llmvs {a.dataset} split{a.split_idx}: {len(out)} videos -> {a.out}")
