# Author: Milad Mirjalili - GVIS, University of León
# Project: GenSum - Unified Reproduction Study of Generative Video Summarizers
# Merges the IEEE Xplore and Scopus exports with the re-run, removes duplicates and
# keeps records whose title, abstract or keywords match the query.

import csv
import glob
import json
import os
import re
import sys
from collections import Counter, defaultdict

REC, ROOT, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)

VS = ["video summarization", "video summarisation", "video summary", "video summaries", "video skim",
      "video-to-text summarization", "keyframe selection", "key frame selection"]
GEN = ["generative adversarial", "gan", "adversarial", "variational autoencoder", "vae", "autoencoder",
       "masked autoencoder", "reconstruction", "diffusion", "denoising", "score-based", "flow matching",
       "large language model", "llm", "language model", "vision-language", "multimodal large language model", "gpt",
       "autoregressive", "captioning", "encoder-decoder", "sequence-to-sequence", "generative", "generation",
       "video generation", "text-to-video", "synthesized", "synthesis", "audio", "speech", "spoken", "narration"]
MM = ["multimodal summarization", "multi-modal summarization", "multimodal abstractive summarization",
      "abstractive summarization"]


def norm_title(t):
    return re.sub(r"[^a-z0-9]", "", (t or "").lower())


def norm_doi(d):
    d = (d or "").strip().lower()
    d = re.sub(r"^https?://(dx\.)?doi\.org/", "", d)
    return d or None


def has_term(text, terms):
    for t in terms:
        if len(t) <= 4 and " " not in t:
            if re.search(r"\b" + re.escape(t) + r"s?\b", text):
                return True
        elif t in text:
            return True
    return False


def query_pass(title, abstract, keywords):
    text = " ".join([title or "", abstract or "", keywords or ""]).lower().replace("summarisation", "summarization")
    q1 = has_term(text, VS) and has_term(text, GEN)
    q2 = has_term(text, MM) and re.search(r"\bvideos?\b", text) is not None
    return bool(q1 or q2)


old = [json.loads(l) for l in open(REC, encoding="utf-8")]
old_doi = {norm_doi(r.get("doi")): r["rid"] for r in old if norm_doi(r.get("doi"))}
old_arx = {r["arxiv"]: r["rid"] for r in old if r.get("arxiv")}
old_tit = {norm_title(r.get("title"))[:80]: r["rid"] for r in old if len(norm_title(r.get("title"))) > 15}

recs = {}
src_count = Counter()


def add(rec, source):
    d, t = norm_doi(rec.get("doi")), norm_title(rec.get("title"))[:80]
    key = ("doi", d) if d else ("t", t)
    for k in ([("doi", d)] if d else []) + [("t", t)]:
        if k in recs:
            key = k
            break
    else:
        for k, v in recs.items():
            if norm_title(v["title"])[:80] == t and len(t) > 15:
                key = k
                break
    if key in recs:
        r = recs[key]
        r["sources"].add(source)
        for f in ("abstract", "doi", "keywords", "venue", "year", "arxiv"):
            if not r.get(f) and rec.get(f):
                r[f] = rec[f]
    else:
        rec = dict(rec)
        rec["sources"] = {source}
        recs[key] = rec
    src_count[source] += 1


for f in sorted(glob.glob(os.path.join(ROOT, "raw", "ieee_*.csv"))):
    q = os.path.basename(f)[5:7]
    for row in csv.DictReader(open(f, encoding="utf-8-sig")):
        add({"title": row["Document Title"], "abstract": row["Abstract"], "doi": row["DOI"],
             "year": row["Publication Year"], "venue": row["Publication Title"],
             "keywords": row.get("Author Keywords", ""), "authors": row["Authors"]}, "IEEE " + q)
for f in sorted(glob.glob(os.path.join(ROOT, "raw", "scopus_*.csv"))):
    q = os.path.basename(f)[7:9]
    for row in csv.DictReader(open(f, encoding="utf-8-sig")):
        add({"title": row.get("Title"), "abstract": row.get("Abstract"), "doi": row.get("DOI"),
             "year": row.get("Year"), "venue": row.get("Source title"),
             "keywords": row.get("Author Keywords", ""), "authors": row.get("Authors")}, "Scopus " + q)
for l in open(os.path.join(ROOT, "rerun_all", "new_records.jsonl"), encoding="utf-8"):
    r = json.loads(l)
    add({"title": r.get("title"), "abstract": r.get("abstract"), "doi": r.get("doi"), "arxiv": r.get("arxiv"),
         "year": r.get("year"), "venue": r.get("venue"), "keywords": ""},
        "rerun " + "/".join(sorted({q.split()[0] for q in (r.get("queries") or ["arXiv/ECCV/ACM MM"])})))

rows = []
for r in recs.values():
    d, t = norm_doi(r.get("doi")), norm_title(r.get("title"))[:80]
    dup = old_doi.get(d) or (old_arx.get(r.get("arxiv")) if r.get("arxiv") else None) or old_tit.get(t)
    r["dup_of"] = dup
    rerun = any(s.startswith("rerun") or s.startswith("Scopus") for s in r["sources"])
    r["query_pass"] = rerun or query_pass(r.get("title"), r.get("abstract"), r.get("keywords"))
    r["sources"] = sorted(r["sources"])
    rows.append(r)

new = [r for r in rows if not r["dup_of"]]
new_pass = [r for r in new if r["query_pass"]]
rerun_new = [r for r in new if any(s.startswith("rerun") for s in r["sources"])]
idmap_path = os.path.join(OUT, "nid_map.json")
idmap = json.load(open(idmap_path, encoding="utf-8")) if os.path.exists(idmap_path) else {}
nxt = max([int(v[1:]) for v in idmap.values()] or [0]) + 1
for r in sorted(new_pass, key=lambda r: (-int(str(r.get("year") or 0)[:4] or 0), r["title"] or "")):
    k = norm_doi(r.get("doi")) or norm_title(r.get("title"))[:80]
    if k not in idmap:
        idmap[k] = f"N{nxt:04d}"
        nxt += 1
    r["nid"] = idmap[k]
json.dump(idmap, open(idmap_path, "w", encoding="utf-8"), indent=0)
with open(os.path.join(OUT, "widened_all.jsonl"), "w", encoding="utf-8") as fo:
    for r in rows:
        fo.write(json.dumps(r, ensure_ascii=False) + "\n")
with open(os.path.join(OUT, "widened_new.jsonl"), "w", encoding="utf-8") as fo:
    for r in sorted(new_pass, key=lambda r: r["nid"]):
        fo.write(json.dumps(r, ensure_ascii=False) + "\n")
ieee_rows = [r for r in rows if any(s.startswith("IEEE") for s in r["sources"])]
log = [f"# Widened search, merge log", "",
       "Rows per export: " + ", ".join(f"{k} {v}" for k, v in sorted(src_count.items())),
       f"Unique records after merging the exports: {len(rows)} (IEEE {len(ieee_rows)})",
       f"Already among the 1,381 records of the first search: {len(rows) - len(new)}",
       f"New records: {len(new)} (of which from the re-run of the first search, OpenAlex, arXiv, ECCV, ACM MM: {len(rerun_new)})",
       f"New records kept for screening (IEEE records matching the query on title, abstract, or author keywords; all Scopus and re-run records): {len(new_pass)}",
       f"New records without the query terms in title, abstract, or author keywords (IEEE matched them on other metadata; dropped): {len(new) - len(new_pass)}",
       f"Scopus records: {sum(1 for r in rows if any(s.startswith('Scopus') for s in r['sources']))}, already in the first search: {sum(1 for r in rows if r['dup_of'] and any(s.startswith('Scopus') for s in r['sources']))}",
       f"IEEE records matching the query on title/abstract/keywords: "
       f"{sum(r['query_pass'] for r in ieee_rows)} of {len(ieee_rows)}",
       f"New records without an abstract: {sum(1 for r in new_pass if not r.get('abstract'))}",
       "Years of the new records: " + str(sorted(Counter(str(r.get('year'))[:4] for r in new_pass).items()))]
open(os.path.join(OUT, "widen_log.md"), "w", encoding="utf-8").write("\n".join(log) + "\n")
print("\n".join(log))
