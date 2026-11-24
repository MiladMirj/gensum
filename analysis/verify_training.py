# Author: Milad Mirjalili - GVIS, University of León
# Project: GenSum - Unified Reproduction Study of Generative Video Summarizers
# Training check of every trained method: did each run train and did it diverge, from the
# training logs and saved scores.

import argparse
import glob
import json
import math
import os
import re
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from last_epoch_diagnostics import Scorer, files_of, load, rank_similarity

F = r"(-?\d+(?:\.\d+)?(?:e[-+]?\d+)?|nan|-?inf)"
FAMILIES = {
    "dr_dsn": dict(start=r"==> Start training", loss=rf"epoch \d+/\d+\s+reward {F}", up=True),
    "gan": dict(start=r"'mode': 'train'|<configs\.Config object at", loss=rf"recon loss {F}"),
    "h_smae": dict(start=r"Starting training", loss=rf"loss = {F}", metric=rf"Test F-score avg/max: {F}/",
                   mname="test F1 (as printed)"),
    "vasnet": dict(start=r"Starting training\.\.\.", loss=rf"Train loss: {F}",
                   metric=rf"Test F-score avg/max: {F}/", mname="test F1 (as printed)"),
    "summdiff": dict(start=r"\[Epoch: 0/", loss=rf"train epoch loss: {F}", metric=rf"VAL  KTau {F}",
                     mname="val tau"),
    "ddpm": dict(start=r"^epoch 10 loss", loss=rf"^epoch \d+ loss {F}", metric=rf"^epoch \d+ loss \S+ val_f1 {F}",
                 mname="val F1"),
    "llmvs": dict(start=r"LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES", loss=rf"loss={F}", metric=rf"val_kTau={F}",
                  mname="val tau (test split, upstream)"),
    "gravit": dict(start=r"Training process started", loss=rf"loss_train: {F}", metric=rf"loss_val: {F}",
                   mname="loss on the test fold"),
    "pgl_sum": dict(),
    "csta": dict(),
}
FAMILY = {"dr_dsn": "dr_dsn", "sum_gan_aae": "gan", "sum_gan_aae_noadv": "gan", "ac_sum_gan": "gan",
          "h_smae": "h_smae", "summdiff": "summdiff", "summdiff_indiv": "summdiff", "ddpm_shang": "ddpm",
          "ddpm_shang_noinit": "ddpm", "llmvs": "llmvs", "pgl_sum": "pgl_sum", "csta": "csta", "vasnet": "vasnet",
          "gravit": "gravit", "summdiff_last": "summdiff", "summdiff_indiv_last": "summdiff",
          "ddpm_shang_last": "ddpm", "ddpm_shang_noinit_last": "ddpm"}
FAMILY.update({f"{m}_cap": FAMILY[m] for m in ("dr_dsn", "h_smae", "llmvs", "vasnet", "csta", "gravit")})
FAMILY.update({f"{m}_val20": FAMILY[m] for m in ("llmvs", "vasnet", "csta", "gravit", "pgl_sum")})
FAMILY.update({"summdiff_cap": "summdiff", "summdiff_val20": "summdiff", "ddpm_shang_cap": "ddpm",
               "ddpm_shang_noinit_cap": "ddpm"})
LAST_RECIPE = ("summdiff_last", "summdiff_indiv_last", "ddpm_shang_last", "ddpm_shang_noinit_last", "summdiff_cap",
               "summdiff_val20", "ddpm_shang_cap", "ddpm_shang_noinit_cap")
GAN = ("sum_gan_aae", "sum_gan_aae_noadv", "ac_sum_gan")
DSNAME = {"tvsum": "TVSum", "summe": "SumMe"}
SKIP_LOGS = ("gsb-smoke", "gsb-capsmoke", "gsb-check")
CSTA_EPOCHS = 100


def identify(text, fname):
    m = re.search(r"task \d+ -> method=(\S+) dataset=(\S+) seed=(\d+)", text)
    if m:
        return m.group(1), m.group(2), int(m.group(3))
    m = re.search(r"task \d+ -> (\S+) (tvsum|summe) seed=(\d+)", text)
    if m:
        return m.group(1), m.group(2), int(m.group(3))
    m = re.match(r"gsb-llmvs_\d+_(\d+)\.out$", fname)
    if m:
        i = int(m.group(1))
        return "llmvs", ("tvsum", "summe")[i // 3], i % 3
    for m in re.finditer(r"\[md\] (\S+) (tvsum|summe) seed(\d+) ->", text):
        if m.group(1) in FAMILY:
            return m.group(1), m.group(2), int(m.group(3))
    return None


def job_order(fname):
    m = re.search(r"_(\d+)(?:_(\d+))?\.out$", fname)
    return (int(m.group(1)), int(m.group(2) or 0)) if m else (0, 0)


def to_f(x):
    try:
        return float(x)
    except ValueError:
        return math.nan


def segments(text, method, ds, seed):
    fam = FAMILIES[FAMILY[method]]
    if FAMILY[method] == "csta":
        return [(k, [], [], None, n) for k, n in csta_epochs(text).items()]
    if not fam:
        return []
    cuts = [m.start() for m in re.finditer(fam["start"], text, re.M)] + [len(text)]
    skipped = {int(k) for k in re.findall(rf"\[md\] {re.escape(method)} {ds} seed{seed} split(\d): already trained",
                                          text)}
    order = [k for k in range(5) if k not in skipped]
    out, untrained = [], None
    for a, b in zip(cuts, cuts[1:]):
        seg = text[a:b]
        loss = [to_f(x) for x in re.findall(fam["loss"], seg, re.M)]
        metric = [to_f(x) for x in re.findall(fam["metric"], seg, re.M)] if fam.get("metric") else []
        if FAMILY[method] == "llmvs":
            if not loss:
                u = re.findall(rf"'val_kTau':\s*(?:tensor\()?{F}", seg)
                untrained = to_f(u[-1]) if u else untrained
                continue
            k = re.search(rf"\[md\] llmvs {ds} split(\d):", seg)
            if not k:
                continue
            out.append((int(k.group(1)), loss, metric, untrained, len(loss)))
            untrained = None
            continue
        if not loss and not metric:
            continue
        if not order:
            break
        out.append((order.pop(0), loss, metric, None, len(loss)))
    return out


def csta_epochs(text):
    cur, seen = None, {}
    for m in re.finditer(r"Split(\d+):|Epoch(\d+)_TRAIN", text):
        if m.group(1):
            cur = int(m.group(1)) - 1
        elif cur is not None:
            seen.setdefault(cur, set()).add(int(m.group(2)))
    return {k: len(v) for k, v in seen.items()}


def _varint(b, i):
    r = s = 0
    while True:
        c = b[i]
        i += 1
        r |= (c & 0x7F) << s
        s += 7
        if c < 0x80:
            return r, i


def _fields(b):
    i = 0
    while i < len(b):
        key, i = _varint(b, i)
        fn, wt = key >> 3, key & 7
        if wt == 0:
            v, i = _varint(b, i)
        elif wt == 1:
            v, i = b[i:i + 8], i + 8
        elif wt == 2:
            n, i = _varint(b, i)
            v, i = b[i:i + n], i + n
        elif wt == 5:
            v, i = b[i:i + 4], i + 4
        else:
            return
        yield fn, wt, v


def tb_scalars(path, tag):
    data, i, out = open(path, "rb").read(), 0, {}
    while i + 12 <= len(data):
        (n,) = struct.unpack_from("<Q", data, i)
        rec, i = data[i + 12:i + 12 + n], i + 12 + n + 4
        step, vals = 0, []
        for fn, wt, v in _fields(rec):
            if fn == 2 and wt == 0:
                step = v
            elif fn == 5 and wt == 2:
                for fn2, wt2, val in _fields(v):
                    if fn2 == 1 and wt2 == 2:
                        d = {f3: x for f3, _, x in _fields(val)}
                        if d.get(1, b"").decode("utf-8", "replace") == tag and 2 in d:
                            vals.append(struct.unpack("<f", d[2])[0])
        for x in vals:
            out[step] = x
    return [out[s] for s in sorted(out)]


def pgl_loss(repo, runs, ds, seed, k, method="pgl_sum"):
    ev = glob.glob(os.path.join(repo, runs, method, ds, f"seed{seed}", DSNAME[ds], "logs", f"split{k}",
                                "events.out.tfevents.*"))
    if not ev:
        return None
    stamp = lambda p: int(re.search(r"tfevents\.(\d+)", p).group(1)) if re.search(r"tfevents\.(\d+)", p) else 0
    return tb_scalars(max(ev, key=stamp), "loss_epoch")


def early_scores(repo, runs, preds, method, ds, seed, k):
    d = os.path.join(repo, runs, method, ds, f"seed{seed}", DSNAME[ds], "results", f"split{k}")
    if method in GAN:
        p = os.path.join(d, f"{DSNAME[ds]}_-1.json")
        return (p, "untrained") if os.path.exists(p) else (None, None)
    if method.startswith("pgl_sum"):
        p = os.path.join(d, f"{DSNAME[ds]}_0.json")
        return (p, "after epoch 1") if os.path.exists(p) else (None, None)
    if method.startswith("csta"):
        p = os.path.join(repo, runs, "csta", ds, f"seed{seed}", "untrained", f"split{k}.json")
        return (p, "untrained") if os.path.exists(p) else (None, None)
    if (method in LAST_RECIPE and method.startswith("summdiff")) or method.endswith("_last"):
        init = files_of(repo, runs, preds, method, ds, seed, k)[1]
        return (init, "untrained") if init else (None, None)
    cap = os.path.join(repo, runs, method, ds, f"seed{seed}", "capture", f"split{k}")
    for name, kind in (("init.json", "untrained"), ("ep000_v2.json", "after epoch 1"), ("ep000.json", "after epoch 1")):
        if os.path.exists(os.path.join(cap, name)):
            return os.path.join(cap, name), kind
    return None, None


def degenerate(pred):
    n_const = n_nonfin = 0
    for v in pred.values():
        x = np.asarray(v, dtype=np.float64)
        if x.size == 0 or not np.all(np.isfinite(x)):
            n_nonfin += 1
        elif np.ptp(x) <= 1e-6 * max(1.0, float(np.abs(x).max())):
            n_const += 1
    return n_const, n_nonfin


def first_last(series):
    clean = [v for v in series if math.isfinite(v)]
    if len(clean) < 3:
        return math.nan, math.nan
    k = max(1, len(clean) // 10)
    return float(np.mean(clean[:k])), float(np.mean(clean[-k:]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", default="outputs/cluster")
    ap.add_argument("--repo", default=".")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--preds", default="preds")
    ap.add_argument("--data_root", default=os.environ.get("GSB_DATA_ROOT"),
                    help="for Kendall tau of the early and final networks (skipped without it)")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--out", default="results/TRAINING_CHECK.md")
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]

    final, n_logs, n_smoke, n_superseded = {}, 0, 0, 0
    for f in sorted(glob.glob(os.path.join(a.logs, "*.out")), key=lambda p: job_order(os.path.basename(p))):
        name = os.path.basename(f)
        if name.startswith(SKIP_LOGS):
            n_smoke += name.startswith(("gsb-smoke", "gsb-capsmoke"))
            continue
        text = open(f, encoding="utf-8", errors="replace").read().replace("\r", "\n")
        ident = identify(text, name)
        if not ident or ident[0] not in FAMILY:
            continue
        n_logs += 1
        method, ds, seed = ident
        for k, loss, metric, untrained, n in segments(text, method, ds, seed):
            key = (method, ds, seed, k)
            n_superseded += key in final
            final[key] = dict(source=f"log {name[:-4]}", loss=loss, metric=metric, untrained_metric=untrained, n=n)

    scorers = {}
    if a.data_root and os.path.isdir(a.data_root):
        for ds in DSNAME:
            try:
                scorers[ds] = Scorer(a.data_root, ds)
            except (OSError, KeyError) as e:
                print(f"[warn] no tau for {ds}: {e}")

    rows = []
    for method, fam in FAMILY.items():
        for ds in DSNAME:
            for seed in seeds:
                for k in range(5):
                    pred_p = os.path.join(a.repo, a.preds, method, ds, f"seed{seed}", f"split{k}.json")
                    if not os.path.exists(pred_p):
                        continue
                    r = dict(method=method, ds=ds, seed=seed, split=k, source="--", loss=[], metric=[], n=0,
                             untrained_metric=None, up=FAMILIES[fam].get("up", False))
                    r.update(final.get((method, ds, seed, k), {}))
                    if method in LAST_RECIPE:
                        log_p = files_of(a.repo, a.runs, a.preds, method, ds, seed, k)[0]
                        if log_p:
                            tl = json.load(open(log_p, encoding="utf-8"))
                            r.update(source="trainlog json", loss=[float(x) for x in tl["loss"]],
                                     metric=[float(x) for x in tl.get("val_ktau", [])], n=len(tl["loss"]))
                    if method.startswith("pgl_sum"):
                        tb = pgl_loss(a.repo, a.runs, ds, seed, k, method)
                        if tb:
                            r.update(source="tensorboard", loss=tb, n=len(tb))
                    pred = load(pred_p)
                    r["n_videos"] = len(pred)
                    r["const"], r["nonfin"] = degenerate(pred)
                    ep, kind = early_scores(a.repo, a.runs, a.preds, method, ds, seed, k)
                    r["early_kind"] = kind
                    if ep:
                        early = {v: x for v, x in load(ep).items() if v in pred}
                        r["same"] = rank_similarity(pred, early)
                        if ds in scorers:
                            r["tau_early"] = scorers[ds].score(early)[1]
                            r["tau_final"] = scorers[ds].score(pred)[1]
                    flags = []
                    if fam == "csta":
                        if r["n"] == 0:
                            flags.append("NO-RECORD")
                        elif r["n"] < CSTA_EPOCHS:
                            flags.append("SHORT")
                    elif r["source"] == "--":
                        flags.append("NO-RECORD")
                    else:
                        r["first"], r["last"] = first_last(r["loss"])
                        if len(r["loss"]) < 3:
                            flags.append("SHORT")
                        if any(not math.isfinite(v) for v in r["loss"]):
                            flags.append("NAN")
                        if math.isfinite(r["first"]):
                            dropped = r["last"] > r["first"] if r["up"] else r["last"] < 0.95 * r["first"]
                            r["dropped"] = dropped
                            if not dropped:
                                flags.append("NO-DROP")
                    fm = [v for v in r["metric"] if math.isfinite(v)]
                    if fm:
                        r["m_first"], r["m_last"] = fm[0], fm[-1]
                    if r.get("same", 0) > 0.95:
                        flags.append("NEAR-INIT")
                    if r["const"]:
                        flags.append("CONSTANT")
                    if r["nonfin"]:
                        flags.append("NON-FINITE")
                    r["flags"] = flags
                    rows.append(r)

    def f(x, d=3):
        return "--" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{d}f}"

    def mean(xs):
        xs = [x for x in xs if x is not None and math.isfinite(x)]
        return float(np.mean(xs)) if xs else math.nan

    lines = ["# Training check: did every trained method train?", "",
             f"Read {n_logs} SLURM logs ({n_smoke} smoke-test logs skipped); for each method / dataset / seed / split "
             f"only the last job that trained it is kept ({n_superseded} earlier attempts replaced). Loss: mean of "
             "the first and of the last 10% of the logged points (DR-DSN: reward). `same ranking`: mean Kendall tau "
             "between the final test scores and those of the early network (1 = identical). tau: Kendall, TVSum per "
             "annotator, SumMe against the user consensus, raw scores. Everything here is a diagnostic; see "
             "analysis/verify_training.py for the sources.", "",
             "## Per method and dataset", "",
             "| method | ds | split-runs | with a record | loss end/start, median [min, max] | loss fell | "
             "metric first -> last | early network | same ranking | tau early -> final | constant / non-finite "
             "videos | flagged split-runs |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for method, fam in FAMILY.items():
        for ds in DSNAME:
            rr = [r for r in rows if r["method"] == method and r["ds"] == ds]
            if not rr:
                continue
            rec = [r for r in rr if r["source"] != "--"]
            if fam == "csta":
                rec_s, loss_s, fell = f"{len(rec)} (epochs: {min(r['n'] for r in rec) if rec else 0}-" \
                                      f"{max(r['n'] for r in rec) if rec else 0})", "not written by the code", "--"
            else:
                ratios = [r["last"] / r["first"] for r in rec if math.isfinite(r.get("first", math.nan))
                          and r["first"]]
                loss_s = (f"{np.median(ratios):.3f} [{min(ratios):.3f}, {max(ratios):.3f}]" if ratios else "--")
                fell = f"{sum(bool(r.get('dropped')) for r in rec)}/{len(rec)}" + (" (reward rose)" if rr[0]["up"]
                                                                                    else "")
                rec_s = str(len(rec))
            mname = FAMILIES[fam].get("mname")
            if method.startswith("summdiff") and method in LAST_RECIPE:
                mname = ("val tau (SumForge's carve-out)" if method.endswith("_val20")
                         else "fit tau (carve-out inside the training set)")
            elif method.startswith("llmvs") and method.endswith("_val20"):
                mname = "val tau (validation + test videos, upstream)"
            met = (f"{mname}: {f(mean([r.get('m_first') for r in rr]))} -> {f(mean([r.get('m_last') for r in rr]))}"
                   if mname and any("m_first" in r for r in rr) else "--")
            if method.startswith("llmvs") and any(r.get("untrained_metric") is not None for r in rr):
                met += f"; untrained {f(mean([r.get('untrained_metric') for r in rr]))}"
            kinds = {r["early_kind"] for r in rr if r["early_kind"]}
            same = f(mean([r.get("same") for r in rr])) if kinds else "--"
            taus = (f"{f(mean([r.get('tau_early') for r in rr]))} -> {f(mean([r.get('tau_final') for r in rr]))}"
                    if any("tau_early" in r for r in rr) else "--")
            nv = sum(r["n_videos"] for r in rr)
            counts = {}
            for r in rr:
                for fl in r["flags"]:
                    counts[fl] = counts.get(fl, 0) + 1
            lines.append(f"| {method} | {ds} | {len(rr)} | {rec_s} | {loss_s} | {fell} | {met} | "
                         f"{', '.join(sorted(kinds)) or '--'} | {same} | {taus} | "
                         f"{sum(r['const'] for r in rr)} / {sum(r['nonfin'] for r in rr)} of {nv} | "
                         f"{', '.join(f'{k} {v}' for k, v in sorted(counts.items())) or 'none'} |")
    lines += ["", "## Per split-run", "",
              "| method | ds | seed | split | source | points | loss start | loss end | metric first | metric last | "
              "same ranking | tau early | tau final | constant | non-finite | flags |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['method']} | {r['ds']} | {r['seed']} | {r['split']} | {r['source']} | {r['n']} | "
                     f"{f(r.get('first'), 4)} | {f(r.get('last'), 4)} | {f(r.get('m_first'))} | {f(r.get('m_last'))} | "
                     f"{f(r.get('same'))} | {f(r.get('tau_early'))} | {f(r.get('tau_final'))} | {r['const']} | "
                     f"{r['nonfin']} | {' '.join(r['flags']) or 'ok'} |")
    flagged = [r for r in rows if r["flags"]]
    lines += ["", f"{len(rows)} split-runs with predictions, {len(flagged)} flagged."]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    open(a.out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print(f"[md] training check: {len(rows)} split-runs, {len(flagged)} flagged, {n_superseded} earlier attempts "
          f"replaced -> {a.out}")


if __name__ == "__main__":
    main()
