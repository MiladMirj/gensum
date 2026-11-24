# Author: Milad Mirjalili - GVIS, University of León
# Project: GenSum - Unified Reproduction Study of Generative Video Summarizers
# Zero-shot video summarization with Qwen2.5-VL: the model rates the shots of each window
# from 0 to 9, read as generated digits and as expected ratings from the token probabilities.

import argparse
import glob
import json
import os
import re
import sys
import tempfile
import time

import cv2
import h5py
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "eval"))
from unified_eval import load_tvsum_annotations, tvsum_key_to_id

ANSWER_FORMAT = ('Answer only with a JSON object with one key "scores" whose value is a list of exactly {n} '
                 'single-digit integers from 0 to 9, one per shot in the order listed; for example, for three shots: '
                 '{{"scores": [4, 9, 2]}}.')
COT_ANSWER_FORMAT = ('Answer only with a JSON object with two keys: "reasons", a list of exactly {n} short sentences, '
                     'one per shot in the order listed, and then "scores", a list of exactly {n} single-digit '
                     'integers from 0 to 9 in the same order; for example, for two shots: '
                     '{{"reasons": ["A person opens the gift, the main event.", "The empty room again."], '
                     '"scores": [8, 1]}}.')
PROMPT_VERSION = 4
SCALE_MAX = 9

PROMPTS = [
    "You are creating a short summary of this video. The video is divided into the shots listed below. "
    "Rate how important each shot is for a viewer who wants to understand the video in a short time, "
    "on a scale from 0 (not important) to 9 (essential).\n{shots}\n"
    + ANSWER_FORMAT,
    "Watch this video. Which of the following shots would you keep in a highlight reel that is 15% of the "
    "original length? Give each shot an interest score from 0 to 9.\n{shots}\n"
    + ANSWER_FORMAT,
    "Score each shot of this video from 0 to 9 according to how informative and representative it is of "
    "the main content of the whole video. Redundant or uneventful shots should get low scores.\n{shots}\n"
    + ANSWER_FORMAT,
    "You are creating a short summary of this video. The video is divided into the shots listed below. "
    "For each shot, first write one short sentence that says what happens in it and whether it matters for "
    "a viewer who wants to understand the video in a short time. Then rate how important each shot is, "
    "on a scale from 0 (not important) to 9 (essential).\n{shots}\n"
    + COT_ANSWER_FORMAT,
]


def find_video(video_dir, name):
    for ext in (".mp4", ".webm", ".mkv", ".avi", ".mov"):
        hits = glob.glob(os.path.join(video_dir, name + ext))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"no video file for {name} in {video_dir}")


def read_frames(path, start_s, end_s, fps, max_side):
    cap = cv2.VideoCapture(path)
    native = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames, t = [], start_s
    while t < end_s:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * native)))
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        scale = max_side / max(h, w)
        if scale < 1:
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
        frames.append(frame)
        t += 1.0 / fps
    cap.release()
    return frames, native


NUMBER = r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])"


def parse_scores(text, n):
    scores, status = None, "json"
    m = re.search(r'"scores"\s*:\s*\[([^\]]*)\]', text, re.S)
    if m:
        scores = [float(x) for x in re.findall(NUMBER, m.group(1))]
    if not scores:
        match = re.search(r"\{.*\}", text, re.S)
        try:
            scores = [float(x) for x in json.loads(match.group(0))["scores"]] if match else None
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            scores = None
    if not scores:
        scores, status = [float(x) for x in re.findall(NUMBER, text)], "numbers"
    scores = scores[:n]
    if len(scores) < n:
        status = "padded" if scores else "empty"
        print(f"[warn] expected {n} scores, got {len(scores)}; padding with the mean", flush=True)
        fill = float(np.mean(scores)) if scores else 5.0
        scores += [fill] * (n - len(scores))
    return np.clip(np.array(scores, dtype=np.float64), 0, SCALE_MAX) / SCALE_MAX, status


def expected_scores(tokenizer, gen_ids, logits, answer, n, digit_ids):
    m = re.search(r'"scores"\s*:\s*\[([^\]]*)\]', answer, re.S)
    if not m:
        return None, 0.0, "no_list"
    lo = m.start(1)
    starts, text = [], ""
    for t in range(len(gen_ids)):
        starts.append(len(text))
        text = tokenizer.decode(gen_ids[:t + 1], skip_special_tokens=True)
    if text != answer:
        return None, 0.0, "decode_mismatch"
    ends = starts[1:] + [len(text)]
    digit_token_at = {}
    for t, (a, b) in enumerate(zip(starts, ends)):
        piece = text[a:b]
        core = piece.strip()
        if len(core) == 1 and core.isdigit():
            digit_token_at[a + piece.index(core)] = t
    digits = torch.arange(10, dtype=torch.float32)
    vals, masses, from_logits = [], [], 0
    for num in re.finditer(NUMBER, m.group(1)):
        if len(vals) == n:
            break
        t = digit_token_at.get(lo + num.start())
        if len(num.group(0)) == 1 and t is not None:
            prob = torch.softmax(logits[t].float(), dim=-1)[digit_ids].cpu()
            masses.append(float(prob.sum()))
            vals.append(float((prob / prob.sum() * digits).sum()) / SCALE_MAX)
            from_logits += 1
        else:
            vals.append(min(max(float(num.group(0)), 0.0), SCALE_MAX) / SCALE_MAX)
    mass = float(np.mean(masses)) if masses else 0.0
    if len(vals) < n:
        return None, mass, f"count {len(vals)}<{n}"
    return np.array(vals), mass, "ok" if from_logits == n else f"partial {from_logits}/{n}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--h5", required=True)
    p.add_argument("--dataset", required=True, choices=["summe", "tvsum"])
    p.add_argument("--video_dir", required=True)
    p.add_argument("--anno", default=None, help="TVSum ydata-anno.tsv (maps video_i -> YouTube id)")
    p.add_argument("--splits", required=True, help="only test videos are scored; output split{K}.json")
    p.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "auto"])
    p.add_argument("--prompt_id", type=int, default=0)
    p.add_argument("--fps", type=float, default=1.0)
    p.add_argument("--window_s", type=float, default=120.0, help="seconds per window")
    p.add_argument("--overlap_s", type=float, default=20.0)
    p.add_argument("--max_side", type=int, default=448)
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--load_4bit", action="store_true",
                   help="bitsandbytes NF4 on one GPU (avoids splitting the model over GPUs)")
    p.add_argument("--awq_backend", default=os.environ.get("GSB_AWQ_BACKEND", "torch_awq"),
                   help="kernel for AWQ checkpoints (transformers AwqBackend); '' = library default")
    p.add_argument("--out_dir", required=True, help="expected (probability-weighted) ratings: the reported method")
    p.add_argument("--argmax_out_dir", default=None, help="generated digits: the integer ablation (optional)")
    args = p.parse_args()

    import inspect

    from qwen_vl_utils import process_vision_info
    global VIDEO_KWARGS
    VIDEO_KWARGS = "return_video_kwargs" in inspect.signature(process_vision_info).parameters
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    dtype = "auto" if args.dtype == "auto" else getattr(torch, args.dtype)
    load_kw, is_awq = {}, False
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(args.model)
    quant = getattr(config, "quantization_config", None)
    if isinstance(quant, dict) and quant.get("quant_method") == "awq" and args.awq_backend:
        quant["backend"] = args.awq_backend
        skip = list(quant.get("modules_to_not_convert") or [])
        quant["modules_to_not_convert"] = skip + [f"model.{m}" for m in skip if not m.startswith("model.")]
        load_kw["config"], is_awq = config, True
        print(f"[md] AWQ checkpoint, backend {args.awq_backend}, not quantized: {quant['modules_to_not_convert']}")
    if args.load_4bit:
        from transformers import BitsAndBytesConfig
        load_kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                            bnb_4bit_compute_dtype=torch.bfloat16,
                                                            llm_int8_skip_modules=["visual", "lm_head"])
        print("[md] bitsandbytes NF4 (4-bit language model, bf16 vision encoder and lm_head) on one GPU", flush=True)
    elif torch.cuda.device_count() > 1:
        from p2p_host import p2p_ok, route_via_host
        direct = p2p_ok()
        if not all(direct.values()):
            route_via_host()
            routed = p2p_ok()
            if not all(routed.values()):
                raise SystemExit(f"[md] FAIL: GPU-to-GPU copies corrupted even through the host: {routed}")
            print(f"[md] direct GPU-to-GPU copies corrupted ({sum(not v for v in direct.values())} of {len(direct)} "
                  f"pairs): every copy between GPUs goes through host memory, checked intact", flush=True)
        else:
            print(f"[md] direct GPU-to-GPU copies intact on {torch.cuda.device_count()} GPUs", flush=True)
    model, info = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=dtype, device_map="auto", output_loading_info=True, **load_kw)
    n_dev = len({str(d) for d in getattr(model, "hf_device_map", {}).values()})
    print(f"[md] model placed on {n_dev or 1} device(s)", flush=True)
    missing = sorted(info.get("missing_keys") or [])
    if missing:
        raise SystemExit(f"[md] FAIL: {len(missing)} weights missing from the checkpoint (randomly initialised), "
                         f"e.g. {missing[:3]}")
    if is_awq:
        n_cast = 0
        for t in list(model.parameters()) + list(model.buffers()):
            if t.dtype == torch.bfloat16:
                t.data = t.data.to(torch.float16)
                n_cast += 1
        print(f"[md] AWQ: {n_cast} bfloat16 tensors cast to float16")
    print(f"[md] all weights loaded; parameter dtypes: {sorted({str(p.dtype) for p in model.parameters()})}")
    processor = AutoProcessor.from_pretrained(args.model)
    digit_ids = [processor.tokenizer.convert_tokens_to_ids(str(d)) for d in range(10)]
    assert [processor.tokenizer.decode([i]) for i in digit_ids] == [str(d) for d in range(10)], \
        "the tokenizer does not have one token per digit: the expected rating would be wrong"

    with h5py.File(args.h5, "r") as h5:
        meta = {k: {"picks": h5[k]["picks"][...], "n_frames": int(np.array(h5[k]["n_frames"])),
                    "change_points": h5[k]["change_points"][...],
                    "name": h5[k]["video_name"][()].decode() if "video_name" in h5[k] else None}
                for k in h5.keys()}
    if args.dataset == "tvsum":
        key_to_id = tvsum_key_to_id(meta.keys(), load_tvsum_annotations(args.anno))
        for k in meta:
            meta[k]["name"] = key_to_id[k]

    cache_path = os.path.join(args.out_dir, f"shot_scores_cache_v{PROMPT_VERSION}.json")
    raw_path = os.path.join(args.out_dir, f"raw_answers_v{PROMPT_VERSION}.jsonl")
    stats = {"windows": 0, "no_frames": 0, "json": 0, "numbers": 0, "padded": 0, "empty": 0,
             "extra": 0, "ev_partial": 0, "ev_fallback": 0, "ev_reasons": {}}
    os.makedirs(args.out_dir, exist_ok=True)
    cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
    splits = json.load(open(args.splits, encoding="utf-8"))
    needed = sorted({k.split("/")[-1] for s in splits for k in s["test_keys"]})

    for key in needed:
        if key in cache:
            continue
        m = meta[key]
        path = find_video(args.video_dir, m["name"])
        _, native = read_frames(path, 0, 0, args.fps, args.max_side)
        shots_s = m["change_points"].astype(np.float64) / native
        duration = m["n_frames"] / native
        sums, sums_ev, counts = np.zeros(len(shots_s)), np.zeros(len(shots_s)), np.zeros(len(shots_s))
        start = 0.0
        while start < duration:
            end = min(start + args.window_s, duration)
            idx = [i for i, (a, b) in enumerate(shots_s) if b >= start and a < end]
            frames, _ = read_frames(path, start, end, args.fps, args.max_side)
            if idx and not frames:
                stats["no_frames"] += 1
                print(f"[warn] {key}: decoded 0 frames in [{start:.0f}s, {end:.0f}s) of {path}; window skipped",
                      flush=True)
            if idx and frames:
                with tempfile.TemporaryDirectory() as tmp:
                    files = []
                    for j, f in enumerate(frames):
                        fp = os.path.join(tmp, f"{j:05d}.jpg")
                        cv2.imwrite(fp, f)
                        files.append("file://" + fp.replace("\\", "/"))
                    shot_text = "\n".join(
                        f"Shot {n + 1}: {max(shots_s[i][0], start) - start:.1f}s - {min(shots_s[i][1], end) - start:.1f}s"
                        for n, i in enumerate(idx))
                    prompt = PROMPTS[args.prompt_id].format(shots=shot_text, n=len(idx))
                    messages = [{"role": "user", "content": [
                        {"type": "video", "video": files, "fps": args.fps},
                        {"type": "text", "text": prompt}]}]
                    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    if VIDEO_KWARGS:
                        image_inputs, video_inputs, video_kwargs = process_vision_info(messages, return_video_kwargs=True)
                    else:
                        (image_inputs, video_inputs), video_kwargs = process_vision_info(messages), {}
                    inputs = processor(text=[text], images=image_inputs, videos=video_inputs, padding=True,
                                       return_tensors="pt", **video_kwargs).to(model.device)
                    print(f"[md] {key} [{start:.0f}s, {end:.0f}s): {len(frames)} frames, {len(idx)} shots, "
                          f"{inputs.input_ids.shape[1]} input tokens", flush=True)
                    t_gen = time.time()
                    with torch.no_grad():
                        out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                                             return_dict_in_generate=True, output_logits=True)
                    print(f"[md]   generated {out.sequences.shape[1] - inputs.input_ids.shape[1]} tokens in "
                          f"{time.time() - t_gen:.1f} s", flush=True)
                    if not all(bool(torch.isfinite(lg).all()) for lg in out.logits):
                        stats["nonfinite"] = stats.get("nonfinite", 0) + 1
                        if stats.get("generated", 0) == 0:
                            raise SystemExit("[md] FAIL: non-finite logits on the first window")
                    stats["generated"] = stats.get("generated", 0) + 1
                    gen_ids = out.sequences[0, inputs.input_ids.shape[1]:].tolist()
                    answer = processor.tokenizer.decode(gen_ids, skip_special_tokens=True)
                    ev, mass, ev_status = expected_scores(processor.tokenizer, gen_ids,
                                                          [lg[0] for lg in out.logits], answer, len(idx), digit_ids)
                scores, status = parse_scores(answer, len(idx))
                listed = re.search(r'"scores"\s*:\s*\[([^\]]*)\]', answer, re.S)
                n_listed = len(re.findall(NUMBER, listed.group(1))) if listed else 0
                if n_listed > len(idx):
                    stats["extra"] += 1
                if ev is None:
                    ev = scores
                    stats["ev_fallback"] += 1
                elif ev_status != "ok":
                    stats["ev_partial"] += 1
                if ev_status != "ok":
                    reason = ev_status.split(" ")[0]
                    stats["ev_reasons"][reason] = stats["ev_reasons"].get(reason, 0) + 1
                stats["windows"] += 1
                stats[status] += 1
                with open(raw_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"key": key, "start": start, "end": end, "n_shots": len(idx),
                                         "n_frames": len(frames), "status": status, "ev_status": ev_status,
                                         "digit_mass": round(mass, 4),
                                         "expected": np.round(ev * SCALE_MAX, 3).tolist(), "answer": answer}) + "\n")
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

    const = {kind: sum(1 for key in needed if np.ptp(np.asarray(cache[key][kind])) <= 1e-9)
             for kind in ("expected", "argmax")}
    print(f"[md] qwen windows this run: {stats['windows']} scored ({stats['json']} JSON, {stats['numbers']} "
          f"bare numbers, {stats['padded']} padded, {stats['empty']} empty; {stats['extra']} listed more ratings "
          f"than shots, first n used; expected rating: "
          f"{stats['windows'] - stats['ev_partial'] - stats['ev_fallback']} all from logits, {stats['ev_partial']} "
          f"partly, {stats['ev_fallback']} not at all, reasons {stats['ev_reasons']}), {stats['no_frames']} with "
          f"no decoded frames; videos with constant shot "
          f"scores: expected {const['expected']}/{len(needed)}, argmax {const['argmax']}/{len(needed)}; "
          f"raw answers in {raw_path}; windows with non-finite logits: {stats.get('nonfinite', 0)}", flush=True)
    if stats["windows"] and stats["padded"] + stats["empty"] == stats["windows"]:
        raise SystemExit("[md] FAIL: no window returned the requested number of scores (see the raw answers)")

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
