# Author: Milad Mirjalili - GVIS, University of León
# Project: GenSum - Unified Reproduction Study of Generative Video Summarizers
# Regenerates the LLMVS embeddings (captions with LLaVA-1.5, ratings with Llama-2-13B-chat)
# following the LLMVS paper, since the released embeddings are no longer available.

import argparse
import json
import os
import re
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "eval"))
from unified_eval import load_tvsum_annotations, tvsum_key_to_id

CAPTION_PROMPT = "Provide a detailed one-sentence description"

INSTRUCTION = (
    "You are an intelligent chatbot designed to critically assess the importance of a central frame within a "
    "specific context. Given a set of consecutive frame descriptions from a video with narrative changes, your "
    "task is to assign an importance score to the central frame based on its narrative contribution. Evaluate the "
    "frame using the following criteria: ---- ##INSTRUCTIONS: 1. **Narrative Significance**: Assign a high score "
    "if the frame captures pivotal plot developments, character milestones, or key conflicts/resolutions. This "
    "measures the frame's impact on the overall story. 2. **Uniqueness and Novelty**: Score highly if the frame "
    "introduces new elements or showcases significant alterations in the story or setting. This reflects the "
    "frame's contribution to refreshing the narrative. 3. **Action and Dynamics**: Give a high score if the frame "
    "depicts crucial actions, events, or is characterized by high energy or movement. This assesses the intensity "
    "and momentum conveyed by the frame. ##NOTE: Keep in mind that the descriptions provided may not fully "
    "capture the essence of the corresponding image. Therefore, it's crucial to consider the overall context when "
    "determining the importance of the central frame. Assess its significance not only based on the explicit "
    "details given but also in the context of the narrative progression and thematic development."
)
QUESTION_TAIL = (
    "Provide your score where the score is an integer value between 0 and 10, with 10 indicating the highest "
    "important frame in a context. DO NOT PROVIDE ANY OTHER OUTPUT TEXT OR EXPLANARION. Only provide the Python "
    "dictionary string."
)
EXAMPLES = [
    (["A man is standing on a ramp next to a car.", "A man is standing on a flatbed truck.",
      "A man is standing on a ramp next to a car.", "A man is standing on a ramp with a blue car on it.",
      "A man is standing in front of a crowd of people.", "A blue shirt with a white collar.",
      "A close up of a piece of cloth.", "A purple wall with a blue stripe.", "A person's arm with a white shirt on.",
      "A person is wearing a purple shirt.", "A man is holding a rock in his hand.",
      "A man is sitting on a chair and holding a car hood.",
      "A man is holding a car door open while another man is holding a piece of paper."], 7, "score: 1"),
    (["A group of people are standing on a roadway near a railroad crossing.",
      "A group of people are standing on a street corner.",
      "A group of people are standing on a ramp in the middle of a street.",
      "A group of people are standing on a road that is blocked off.",
      "A group of people are standing around a car that is stuck in a puddle.",
      "A group of people are standing around a car that is on its side.",
      "A group of people are standing around a car that is on its side."], 4, "score: 5"),
    (["A group of people are standing in the middle of a street.",
      "A group of people are standing in front of a traffic light.",
      "A group of people are standing on a roadway near a railroad crossing.", "A man is standing on a railroad crossing.",
      "A man is standing on a railroad crossing.", "A car is driving on a street with a red light.",
      "A car is driving on a road with a man standing next to a railroad crossing.",
      "A man is pushing a large metal object in front of a train.", "A man is sitting on a couch in the middle of a street.",
      "A car is driving through a red light.", "A man is standing on a railroad crossing."], 6, "score: 9"),
]


def question(captions, central):
    frames = " ".join(f"#{i + 1}: {c}" for i, c in enumerate(captions))
    return (f"Please evaluate the importance score of the central frame #{central} in following {len(captions)} "
            f"frames. Be stingy with scores. ---- {frames} ---- {QUESTION_TAIL}")


def windows(n, w=7):
    half = w // 2
    for t in range(n):
        lo, hi = max(0, t - half), min(n, t + half + 1)
        yield t, lo, hi, t - lo + 1


def video_table(h5_path, dataset, anno):
    with h5py.File(h5_path, "r") as h5:
        meta = {k: {"picks": h5[k]["picks"][...].astype(int), "n_frames": int(np.array(h5[k]["n_frames"])),
                    "name": h5[k]["video_name"][()].decode() if "video_name" in h5[k] else None} for k in h5.keys()}
    if dataset == "tvsum":
        k2id = tvsum_key_to_id(meta.keys(), load_tvsum_annotations(anno))
        for k in meta:
            meta[k]["name"] = k2id[k]
    return meta


def find_video(video_dir, name):
    for ext in (".mp4", ".webm", ".mkv", ".avi", ".mov", ".flv"):
        p = os.path.join(video_dir, name + ext)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"no video for {name} in {video_dir}")


def frames_at(path, picks):
    import cv2
    wanted, out, cap, i, last = set(int(p) for p in picks), {}, cv2.VideoCapture(path), 0, None
    top = max(wanted)
    while i <= top:
        ok, fr = cap.read()
        if not ok:
            break
        if i in wanted:
            out[i] = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        last = fr
        i += 1
    cap.release()
    if last is None:
        raise RuntimeError(f"cannot decode {path}")
    fallback = cv2.cvtColor(last, cv2.COLOR_BGR2RGB)
    return [out.get(int(p), fallback) for p in picks], len(out) < len(wanted)


def caption_videos(keys, meta, video_dir, out_dir, model_id, batch):
    import torch
    from PIL import Image
    from transformers import AutoProcessor, LlavaForConditionalGeneration
    todo = [k for k in keys if not os.path.exists(os.path.join(out_dir, "captions", f"{k}.json"))]
    if not todo:
        return
    proc = AutoProcessor.from_pretrained(model_id)
    proc.tokenizer.padding_side = "left"
    model = LlavaForConditionalGeneration.from_pretrained(model_id, torch_dtype=torch.float16, device_map="auto").eval()
    prompt = f"USER: <image>\n{CAPTION_PROMPT} ASSISTANT:"
    os.makedirs(os.path.join(out_dir, "captions"), exist_ok=True)
    for k in todo:
        frames, padded = frames_at(find_video(video_dir, meta[k]["name"]), meta[k]["picks"])
        caps = []
        for s in range(0, len(frames), batch):
            imgs = [Image.fromarray(f) for f in frames[s:s + batch]]
            inp = proc(images=imgs, text=[prompt] * len(imgs), return_tensors="pt", padding=True).to(model.device)
            inp = {k: v for k, v in inp.items() if k in ("input_ids", "attention_mask", "pixel_values", "image_sizes")}
            inp["pixel_values"] = inp["pixel_values"].to(model.dtype)
            with torch.no_grad():
                gen = model.generate(**inp, max_new_tokens=77, do_sample=False)
            caps += [c.strip() for c in proc.batch_decode(gen[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)]
        json.dump({"captions": caps, "padded_frames": padded}, open(os.path.join(out_dir, "captions", f"{k}.json"), "w"))
        print(f"[md] captions {k}: {len(caps)} frames{' (video shorter than n_frames: padded)' if padded else ''}", flush=True)
    del model
    torch.cuda.empty_cache()


def embed_videos(keys, out_dir, model_id, max_new_tokens=8):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    todo = [k for k in keys if not os.path.exists(os.path.join(out_dir, "emb", f"{k}.npz"))]
    if not todo:
        return
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, device_map="auto").eval()
    msgs = [{"role": "system", "content": INSTRUCTION}]
    for caps, central, ans in EXAMPLES:
        msgs += [{"role": "user", "content": question(caps, central)}, {"role": "assistant", "content": ans}]
    prefix_ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False)
    dev = model.device
    with torch.no_grad():
        pre = model(torch.tensor([prefix_ids], device=dev), use_cache=True)
    cache, n_prefix = pre.past_key_values, len(prefix_ids)
    os.makedirs(os.path.join(out_dir, "emb"), exist_ok=True)
    for k in todo:
        caps = json.load(open(os.path.join(out_dir, "captions", f"{k}.json")))["captions"]
        q_emb, a_emb, answers = [], [], []
        for t, lo, hi, central in windows(len(caps)):
            full = tok.apply_chat_template(msgs + [{"role": "user", "content": question(caps[lo:hi], central)}],
                                           tokenize=True, add_generation_prompt=True)
            assert full[:n_prefix] == prefix_ids, "chat template does not extend the prefix"
            q_ids = torch.tensor([full[n_prefix:]], device=dev)
            with torch.no_grad():
                out = model(q_ids, past_key_values=cache, use_cache=True, output_hidden_states=True)
                q_h = out.hidden_states[-1][0]
                nxt, a_h, a_tok = out.logits[0, -1].argmax(), [], []
                for _ in range(max_new_tokens):
                    if nxt.item() == tok.eos_token_id:
                        break
                    a_tok.append(nxt.item())
                    step = model(nxt.view(1, 1), past_key_values=out.past_key_values, use_cache=True,
                                 output_hidden_states=True)
                    a_h.append(step.hidden_states[-1][0, -1])
                    out, nxt = step, step.logits[0, -1].argmax()
            cache = out.past_key_values
            cache.crop(n_prefix)
            q_emb.append(q_h.max(0).values.float().cpu().numpy())
            a_emb.append((torch.stack(a_h).max(0).values if a_h else q_h.new_zeros(q_h.shape[1])).float().cpu().numpy())
            answers.append(tok.decode(a_tok, skip_special_tokens=True))
        np.savez_compressed(os.path.join(out_dir, "emb", f"{k}.npz"), q=np.stack(q_emb).astype(np.float16),
                            a=np.stack(a_emb).astype(np.float16), answers=np.array(answers))
        print(f"[md] llm embeddings {k}: {len(q_emb)} windows; e.g. answer {ascii(answers[len(answers) // 2])}", flush=True)


def llmvs_key(dataset, h5, k):
    if dataset != "summe":
        return k
    key = str(np.array(h5[k]["video_name"]))[2:-1].replace(" ", "_")
    raw = h5[k]["video_name"][()]
    name = raw.decode() if isinstance(raw, bytes) else str(raw)
    assert key == name.replace(" ", "_"), f"{k}: LLMVS key {key!r} != video name {name!r}"
    return key


def merge(dataset, h5_path, out_dir, llmvs_dir):
    with h5py.File(h5_path, "r") as h5:
        n_steps = {k: len(h5[k]["picks"]) for k in h5.keys()}
        emb_key = {k: llmvs_key(dataset, h5, k) for k in h5.keys()}
    root = os.path.join(llmvs_dir, "llama_emb", f"{dataset}_sum")
    os.makedirs(os.path.join(root, "user_prompt"), exist_ok=True)
    os.makedirs(os.path.join(root, "gen"), exist_ok=True)
    missing = [k for k in n_steps if not os.path.exists(os.path.join(out_dir, "emb", f"{k}.npz"))]
    if missing:
        raise SystemExit(f"missing embeddings for {len(missing)} videos, e.g. {missing[:3]}: rerun the embed shards")
    scores = {}
    with h5py.File(os.path.join(root, "user_prompt", "user_prompt_pool.h5"), "w") as fq, \
            h5py.File(os.path.join(root, "gen", "gen_pool.h5"), "w") as fa:
        for k, n in n_steps.items():
            d = np.load(os.path.join(out_dir, "emb", f"{k}.npz"))
            assert d["q"].shape[0] == n, f"{k}: {d['q'].shape[0]} windows but {n} picks"
            fq.create_dataset(emb_key[k], data=d["q"][:, None, :])
            fa.create_dataset(emb_key[k], data=d["a"][:, None, :])
            scores[k] = [int(m.group(0)) if (m := re.search(r"\d+", str(s))) else -1 for s in d["answers"]]
    json.dump(scores, open(os.path.join(out_dir, "llm_direct_scores.json"), "w"))
    print(f"[md] merged {len(n_steps)} videos into {root} (user_prompt_pool.h5, gen_pool.h5), "
          f"keys as LLMVS reads them, e.g. {next(iter(emb_key.values()))}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["embed", "merge"])
    p.add_argument("--dataset", required=True, choices=["summe", "tvsum"])
    p.add_argument("--h5", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--video_dir")
    p.add_argument("--anno")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--n_shards", type=int, default=1)
    p.add_argument("--captioner", default="llava-hf/llava-1.5-7b-hf")
    p.add_argument("--llm", default="meta-llama/Llama-2-13b-chat-hf")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--llmvs_dir", default="third_party/LLMVS")
    a = p.parse_args()
    if a.stage == "merge":
        merge(a.dataset, a.h5, a.out_dir, a.llmvs_dir)
    else:
        meta = video_table(a.h5, a.dataset, a.anno)
        keys = sorted(meta, key=lambda k: int(k.split("_")[-1]))[a.shard::a.n_shards]
        caption_videos(keys, meta, a.video_dir, a.out_dir, a.captioner, a.batch)
        embed_videos(keys, a.out_dir, a.llm)
