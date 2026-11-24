# Author: Milad Mirjalili - GVIS, University of León
# Project: GenSum - Unified Reproduction Study of Generative Video Summarizers
# First search round: OpenAlex and arXiv queries and the CVF title scan, with the query
# strings, dates and record counts, followed by deduplication.

import argparse
import datetime
import json
import os
import re
import time
import unicodedata
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

MAILTO = os.environ.get("OPENALEX_MAILTO", "")
UA = {"User-Agent": "gensum literature search"}
FROM, TO = "2016-01-01", None

TASK = ('("video summarization" OR "video summarisation" OR "video summary" OR "video summaries" OR "video skim" '
        'OR "video-to-text summarization" OR "keyframe selection" OR "key frame selection")')
GROUPS = {
    "G1 adversarial": '("generative adversarial" OR GAN OR adversarial)',
    "G2 variational / autoencoder": '("variational autoencoder" OR VAE OR autoencoder OR "masked autoencoder" OR reconstruction)',
    "G3 diffusion / flow": '(diffusion OR denoising OR "score-based" OR "flow matching")',
    "G4 autoregressive / language model": ('("large language model" OR LLM OR "language model" OR "vision-language" OR '
                                           '"multimodal large language model" OR GPT OR autoregressive OR captioning OR '
                                           '"encoder-decoder" OR "sequence-to-sequence")'),
    "G5 generative (generic)": "(generative OR generation)",
}
TASK_MM = ('("multimodal summarization" OR "multi-modal summarization" OR "multimodal abstractive summarization" '
           'OR "abstractive summarization")')
GROUPS_MM = {"G6 multimodal / abstractive summarization of videos": "(video OR videos)"}

BOUNDARY = {
    "B1 visual synthesis": (TASK, '("video generation" OR "text-to-video" OR synthesized OR synthesis)'),
    "B2 audio output": (TASK, '(audio OR speech OR spoken OR narration)'),
    "B3 temporal targets (context)": ('("moment retrieval" OR "highlight detection" OR "temporal grounding" OR '
                                      '"temporal action detection")', "(diffusion)"),
}
ARXIV_TASK = '(abs:"video summarization" OR abs:"video summarisation" OR abs:"video summary")'
ARXIV_GROUPS = {
    "A1 adversarial": "(abs:adversarial OR abs:GAN)",
    "A2 variational / autoencoder": "(abs:autoencoder OR abs:variational OR abs:reconstruction)",
    "A3 diffusion / flow": "(abs:diffusion OR abs:denoising)",
    "A4 autoregressive / language model": '(abs:"language model" OR abs:LLM OR abs:"vision-language" OR abs:autoregressive)',
    "A5 generative (generic)": "(abs:generative)",
}


def get(url, as_json=True):
    for attempt in range(6):
        try:
            r = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()
            return json.loads(r) if as_json else r
        except Exception:
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"failed: {url}")


def openalex(query):
    filt = f"title_and_abstract.search:{query},from_publication_date:{FROM},to_publication_date:{TO}"
    out, cursor = [], "*"
    while cursor:
        params = {"filter": filt, "per-page": 200, "cursor": cursor,
                  "select": "id,doi,display_name,publication_year,type,primary_location,"
                            "abstract_inverted_index,ids,authorships"}
        if MAILTO:
            params["mailto"] = MAILTO
        q = urllib.parse.urlencode(params)
        d = get("https://api.openalex.org/works?" + q)
        out += d.get("results", [])
        cursor = d.get("meta", {}).get("next_cursor") if d.get("results") else None
        time.sleep(1.0)
    return out


def abstract(inv):
    if not inv:
        return ""
    pos = sorted((p, w) for w, ps in inv.items() for p in ps)
    return " ".join(w for _, w in pos)


def arxiv(query):
    out, start = [], 0
    ns = {"a": "http://www.w3.org/2005/Atom"}
    while True:
        q = urllib.parse.urlencode({"search_query": query, "start": start, "max_results": 200})
        root = ET.fromstring(get("http://export.arxiv.org/api/query?" + q, as_json=False))
        entries = root.findall("a:entry", ns)
        for e in entries:
            pub = e.find("a:published", ns).text[:10]
            if pub < FROM:
                continue
            out.append({"arxiv": e.find("a:id", ns).text.rsplit("/", 1)[-1].split("v")[0],
                        "title": " ".join(e.find("a:title", ns).text.split()),
                        "abstract": " ".join(e.find("a:summary", ns).text.split()), "year": int(pub[:4]),
                        "venue": "arXiv", "doi": None, "type": "preprint",
                        "first_author": (e.find("a:author/a:name", ns).text if e.find("a:author/a:name", ns) is not None else "")})
        if len(entries) < 200:
            break
        start += 200
        time.sleep(3.5)
    return out


CVF = {"CVPR": range(2016, 2027), "ICCV": range(2017, 2026, 2), "WACV": range(2020, 2027)}


def cvf(conf, year):
    def fetch(url):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}),
                                          timeout=120).read().decode("utf-8", "ignore")
        except Exception:
            return ""
    base = f"https://openaccess.thecvf.com/{conf}{year}"
    pattern = r'<dt class="ptitle"><br><a href="[^"]*">([^<]*)</a>'
    pages = [fetch(base + "?day=all"), fetch(base)]
    titles = sorted({t for h in pages for t in re.findall(pattern, h)})
    if not titles:
        days = sorted(set(re.findall(r'href="(' + conf + str(year) + r'\.py\?day=[0-9-]+)"', pages[1])))
        for d in days:
            titles += re.findall(pattern, fetch("https://openaccess.thecvf.com/" + d))
            time.sleep(1)
    return [{"title": t.strip(), "abstract": "", "year": year, "venue": f"{conf} {year}", "doi": None,
             "arxiv": None, "type": "proceedings-article", "first_author": ""}
            for t in sorted(set(titles)) if re.search("summar", t, re.I)]


def norm(s):
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", s.lower())


def main():
    global TO
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/litsearch")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    TO = datetime.date.today().isoformat()
    log = [f"# Literature search log", "", f"Date of the search: {TO}. Publication dates {FROM} to {TO}.", "",
           "| source | query id | query | records |", "|---|---|---|---|"]
    recs = {}

    def add(r, qid):
        key = ("doi:" + r["doi"].lower()) if r.get("doi") else (("arxiv:" + r["arxiv"]) if r.get("arxiv") else None)
        tkey = "t:" + norm(r["title"])[:80]
        for k in [key, tkey]:
            if k and k in recs:
                recs[k]["queries"] = sorted(set(recs[k]["queries"]) | {qid})
                if recs[k].get("venue") in ("arXiv", None) and r.get("venue") not in ("arXiv", None):
                    recs[k].update({kk: vv for kk, vv in r.items() if kk != "queries"})
                return
        r["queries"] = [qid]
        for k in [key, tkey]:
            if k:
                recs[k] = r

    total = 0
    queries = ([(g, f"{TASK} AND {q}") for g, q in GROUPS.items()]
               + [(g, f"{TASK_MM} AND {q}") for g, q in GROUPS_MM.items()]
               + [(g, f"{t} AND {q}") for g, (t, q) in BOUNDARY.items()])
    for qid, q in queries:
        res = openalex(q)
        total += len(res)
        log.append(f"| OpenAlex | {qid} | `{q}` | {len(res)} |")
        for w in res:
            loc = (w.get("primary_location") or {}).get("source") or {}
            arx = (w.get("ids") or {}).get("arxiv") or ""
            add({"openalex": w["id"], "doi": (w.get("doi") or "").replace("https://doi.org/", "") or None,
                 "arxiv": arx.rsplit("/", 1)[-1] if arx else None, "title": w.get("display_name") or "",
                 "abstract": abstract(w.get("abstract_inverted_index")), "year": w.get("publication_year"),
                 "venue": loc.get("display_name"), "type": w.get("type"),
                 "first_author": ((w.get("authorships") or [{}])[0].get("author") or {}).get("display_name", "")},
                "OA " + qid)
        print(qid, len(res), flush=True)
    for qid, q in ARXIV_GROUPS.items():
        query = f"{ARXIV_TASK} AND {q}"
        res = arxiv(query)
        total += len(res)
        log.append(f"| arXiv API | {qid} | `{query}` | {len(res)} |")
        for r in res:
            add(r, "arXiv " + qid)
        print(qid, len(res), flush=True)
    for conf, years in CVF.items():
        for y in years:
            res = cvf(conf, y)
            total += len(res)
            log.append(f"| CVF Open Access | {conf} {y} | titles containing \"summar\" | {len(res)} |")
            for r in res:
                add(r, f"CVF {conf}")
            time.sleep(2)
    uniq = {id(v): v for v in recs.values()}.values()
    uniq = sorted(uniq, key=lambda r: (-(r.get("year") or 0), r["title"]))
    log += ["", f"Records retrieved over all queries: {total}. After deduplication (DOI, arXiv id, normalized title): "
                f"{len(uniq)}."]
    with open(os.path.join(a.out, "records.jsonl"), "w", encoding="utf-8") as f:
        for r in uniq:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    open(os.path.join(a.out, "queries.md"), "w", encoding="utf-8").write("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
