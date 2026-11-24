# Author: Milad Mirjalili - GVIS, University of León
# Project: GenSum - Unified Reproduction Study of Generative Video Summarizers
# Zero-shot video summarization with LLaVA-OneVision, with the prompts, windows and parsing
# of the Qwen2.5-VL script.

import argparse
import json
import os
import sys
import time

import cv2
import h5py
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qwen_vl_zeroshot as q
from qwen_vl_zeroshot import load_tvsum_annotations, tvsum_key_to_id

TIME_NOTE = "The video is shown at {fps:.2f} frames per second, starting at 0 s.\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--h5", required=True)
    p.add_argument("--dataset", required=True, choices=["summe", "tvsum"])
    p.add_argument("--video_dir", required=True)
    p.add_argument("--anno", default=None)
    p.add_argument("--splits", required=True)
    p.add_argument("--model", default="llava-hf/llava-onevision-qwen2-7b-ov-hf")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--prompt_id", type=int, default=0)
    p.add_argument("--fps", type=float, default=1.0)
    p.add_argument("--max_frames", type=int, default=32, help="uniform subsampling of a window (0: all frames)")
    p.add_argument("--window_s", type=float, default=120.0)
    p.add_argument("--overlap_s", type=float, default=20.0)
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--max_videos", type=int, default=0, help="debug: score only the first n test videos")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--argmax_out_dir", default=None)
    args = p.parse_args()

    from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration

    dtype = getattr(torch, args.dtype)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, info = LlavaOnevisionForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=dtype, output_loading_info=True)
    missing = sorted(info.get("missing_keys") or [])
    if missing:
        raise SystemExit(f"[md] FAIL: {len(missing)} weights missing from the checkpoint, e.g. {missing[:3]}")
    model.to(device).eval()
    processor = AutoProcessor.from_pretrained(args.model)
    tok = processor.tokenizer
    digit_ids = [tok.convert_tokens_to_ids(str(d)) for d in range(10)]
    assert [tok.decode([i]) for i in digit_ids] == [str(d) for d in range(10)], \
        "the tokenizer does not have one token per digit: the expected rating would be wrong"
    print(f"[md] {args.model} on {device}, {args.dtype}; digits are single tokens", flush=True)

    with h5py.File(args.h5, "r") as h5:
        meta = {k: {"picks": h5[k]["picks"][...], "n_frames": int(np.array(h5[k]["n_frames"])),
                    "change_points": h5[k]["change_points"][...],
                    "name": h5[k]["video_name"][()].decode() if "video_name" in h5[k] else None}
                for k in h5.keys()}
    if args.dataset == "tvsum":
        key_to_id = tvsum_key_to_id(meta.keys(), load_tvsum_annotations(args.anno))
        for k in meta:
            meta[k]["name"] = key_to_id[k]

    cache_path = os.path.join(args.out_dir, f"shot_scores_cache_v{q.PROMPT_VERSION}.json")
    raw_path = os.path.join(args.out_dir, f"raw_answers_v{q.PROMPT_VERSION}.jsonl")
    stats = {"windows": 0, "json": 0, "numbers": 0, "padded": 0, "empty": 0, "extra": 0,
             "ev_partial": 0, "ev_fallback": 0, "no_frames": 0}
    os.makedirs(args.out_dir, exist_ok=True)
    cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
    splits = json.load(open(args.splits, encoding="utf-8"))
    needed = sorted({k.split("/")[-1] for s in splits for k in s["test_keys"]})
    if args.max_videos:
        needed = needed[:args.max_videos]

    for key in needed:
        if key in cache:
            continue
        m = meta[key]
        path = q.find_video(args.video_dir, m["name"])
        _, native = q.read_frames(path, 0, 0, args.fps, 448)
        shots_s = m["change_points"].astype(np.float64) / native
        duration = m["n_frames"] / native
        sums, sums_ev, counts = np.zeros(len(shots_s)), np.zeros(len(shots_s)), np.zeros(len(shots_s))
        start = 0.0
        while start < duration:
            end = min(start + args.window_s, duration)
            idx = [i for i, (a, b) in enumerate(shots_s) if b >= start and a < end]
            frames, _ = q.read_frames(path, start, end, args.fps, 448)
            if args.max_frames and len(frames) > args.max_frames:
                keep = np.linspace(0, len(frames) - 1, args.max_frames).round().astype(int)
                frames = [frames[j] for j in keep]
            if idx and not frames:
                stats["no_frames"] += 1
            if idx and frames:
                shot_text = "\n".join(
                    f"Shot {n + 1}: {max(shots_s[i][0], start) - start:.1f}s - {min(shots_s[i][1], end) - start:.1f}s"
                    for n, i in enumerate(idx))
                prompt = TIME_NOTE.format(fps=len(frames) / max(end - start, 1e-6)) + q.PROMPTS[args.prompt_id].format(shots=shot_text, n=len(idx))
                video = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames])
                conv = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": prompt}]}]
                text = processor.apply_chat_template(conv, add_generation_prompt=True)
                inputs = processor(text=text, videos=[video], return_tensors="pt").to(device, dtype)
                t0 = time.time()
                with torch.no_grad():
                    out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                                         return_dict_in_generate=True, output_logits=True)
                gen_ids = out.sequences[0, inputs["input_ids"].shape[1]:].tolist()
                answer = tok.decode(gen_ids, skip_special_tokens=True)
                print(f"[md] {key} [{start:.0f}s, {end:.0f}s): {len(frames)} frames, {len(idx)} shots, "
                      f"{inputs['input_ids'].shape[1]} input tokens, {len(gen_ids)} generated in {time.time() - t0:.1f} s",
                      flush=True)
                ev, mass, ev_status = q.expected_scores(tok, gen_ids, [lg[0] for lg in out.logits], answer,
                                                        len(idx), digit_ids)
                scores, status = q.parse_scores(answer, len(idx))
                listed = q.re.search(r'"scores"\s*:\s*\[([^\]]*)\]', answer, q.re.S)
                if listed and len(q.re.findall(q.NUMBER, listed.group(1))) > len(idx):
                    stats["extra"] += 1
                if ev is None:
                    ev = scores
                    stats["ev_fallback"] += 1
                elif ev_status != "ok":
                    stats["ev_partial"] += 1
                stats["windows"] += 1
                stats[status] += 1
                with open(raw_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"key": key, "start": start, "end": end, "n_shots": len(idx),
                                         "n_frames": len(frames), "status": status, "ev_status": ev_status,
                                         "digit_mass": round(mass, 4),
                                         "expected": np.round(ev * q.SCALE_MAX, 3).tolist(), "answer": answer}) + "\n")
                sums[idx] += scores
                sums_ev[idx] += ev
                counts[idx] += 1
            if end >= duration:
                break
            start = end - args.overlap_s
        mean = lambda v: np.where(counts > 0, v / np.maximum(counts, 1), 0.0)
        cache[key] = {"expected": mean(sums_ev).tolist(), "argmax": mean(sums).tolist()}
        json.dump(cache, open(cache_path, "w"))
        print(f"{key} ({m['name']}): {len(shots_s)} shots scored", flush=True)

    print(f"[md] llava windows this run: {stats}", flush=True)
    if stats["windows"] and stats["padded"] + stats["empty"] == stats["windows"]:
        raise SystemExit("[md] FAIL: no window returned the requested number of scores (see the raw answers)")
    if args.max_videos:
        return
    for kind, out_dir in (("expected", args.out_dir), ("argmax", args.argmax_out_dir)):
        if not out_dir:
            continue
        os.makedirs(out_dir, exist_ok=True)
        for k, split in enumerate(splits):
            preds = {}
            for key in (t.split("/")[-1] for t in split["test_keys"]):
                m, shot_scores = meta[key], np.asarray(cache[key][kind])
                frame = np.zeros(m["n_frames"])
                for (a, b), s in zip(m["change_points"].astype(int), shot_scores):
                    frame[a:b + 1] = s
                preds[key] = frame[np.minimum(m["picks"].astype(int), m["n_frames"] - 1)].tolist()
            json.dump(preds, open(os.path.join(out_dir, f"split{k}.json"), "w"))
        print(f"done ({kind}):", out_dir)


if __name__ == "__main__":
    main()
