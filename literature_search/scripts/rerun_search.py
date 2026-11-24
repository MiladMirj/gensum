# Author: Milad Mirjalili - GVIS, University of León
# Project: GenSum - Unified Reproduction Study of Generative Video Summarizers
# Second search round: re-runs the first-round queries and scans the ECCV and ACM
# Multimedia titles, keeping the records not seen in the first round.

import csv
import datetime
import json
import os
import re
import sys
import time
import unicodedata
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

UA = {"User-Agent": "literature-search-rerun/1.0 (research use)"}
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
    "B1 visual synthesis": '("video generation" OR "text-to-video" OR synthesized OR synthesis)',
    "B2 audio output": "(audio OR speech OR spoken OR narration)",
}
EXTRA = {
    "G6 multimodal / abstractive summarization of videos": ('("multimodal summarization" OR "multi-modal summarization" OR '
                                                            '"multimodal abstractive summarization" OR "abstractive summarization") AND (video OR videos)'),
    "B3 temporal targets (context)": '("moment retrieval" OR "highlight detection" OR "temporal grounding" OR "temporal action detection") AND (diffusion)',
}
ARXIV = {
    "A1 adversarial": "(abs:adversarial OR abs:GAN)",
    "A2 variational / autoencoder": "(abs:autoencoder OR abs:variational OR abs:reconstruction)",
    "A3 diffusion / flow": "(abs:diffusion OR abs:denoising)",
    "A4 autoregressive / language model": '(abs:"language model" OR abs:LLM OR abs:"vision-language" OR abs:autoregressive)',
    "A5 generative (generic)": "(abs:generative)",
}
ARXIV_TASK = '(abs:"video summarization" OR abs:"video summarisation" OR abs:"video summary")'


def get(url, timeout=60):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
        return r.read()


def norm_title(t):
    t = unicodedata.normalize("NFKD", t or "").encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


def inverted_abstract(inv):
    if not inv:
        return ""
    pos = sorted((p, w) for w, ps in inv.items() for p in ps)
    return " ".join(w for _, w in pos)


def openalex_key():
    key = os.environ.get("OPENALEX_API_KEY", "")
    if not key and os.name == "nt":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
                key = winreg.QueryValueEx(k, "OPENALEX_API_KEY")[0]
        except OSError:
            key = ""
    return key.strip()


def openalex(query, today):
    out, cursor = [], "*"
    flt = f"title_and_abstract.search:{query},from_publication_date:2016-01-01,to_publication_date:{today}"
    key = openalex_key()
    while cursor:
        url = ("https://api.openalex.org/works?filter=" + urllib.parse.quote(flt, safe=":,") +
               f"&per-page=200&cursor={urllib.parse.quote(cursor)}" + (f"&api_key={key}" if key else ""))
        data = json.loads(get(url))
        for w in data.get("results", []):
            ids = w.get("ids") or {}
            arx = str(ids.get("arxiv") or "")
            out.append({"openalex": w.get("id"), "doi": (w.get("doi") or "").replace("https://doi.org/", "") or None,
                        "arxiv": arx.rsplit("/", 1)[-1] if arx else None, "title": w.get("title") or "",
                        "abstract": inverted_abstract(w.get("abstract_inverted_index")), "year": w.get("publication_year"),
                        "venue": ((w.get("primary_location") or {}).get("source") or {}).get("display_name"),
                        "type": w.get("type")})
        cursor = (data.get("meta") or {}).get("next_cursor")
        if not data.get("results"):
            break
        time.sleep(0.3)
    return out


def arxiv(query):
    out, start = [], 0
    ns = {"a": "http://www.w3.org/2005/Atom"}
    while True:
        url = ("http://export.arxiv.org/api/query?search_query=" + urllib.parse.quote(query) +
               f"&start={start}&max_results=200")
        root = ET.fromstring(get(url))
        entries = root.findall("a:entry", ns)
        for e in entries:
            aid = e.find("a:id", ns).text.rsplit("/", 1)[-1].split("v")[0]
            year = int(e.find("a:published", ns).text[:4])
            if year < 2016:
                continue
            out.append({"openalex": None, "doi": None, "arxiv": aid, "title": " ".join(e.find("a:title", ns).text.split()),
                        "abstract": " ".join(e.find("a:summary", ns).text.split()), "year": year, "venue": "arXiv",
                        "type": "preprint"})
        if len(entries) < 200:
            break
        start += 200
        time.sleep(3.5)
    return out


def ecva_scan():
    html = get("https://www.ecva.net/papers.php").decode("utf-8", "ignore")
    out = []
    for url, year, title in re.findall(r"<a href='(papers/eccv_(\d{4})[^']*)'>([^<]*)</a>", html):
        if "summar" in title.lower() and int(year) >= 2016:
            out.append({"openalex": None, "doi": None, "arxiv": None, "title": " ".join(title.split()), "abstract": "",
                        "year": int(year), "venue": f"ECCV {year}", "type": "conference",
                        "link": "https://www.ecva.net/" + url})
    return out


def crossref_acm_mm():
    out, seen = [], set()
    for term in ("summarization", "summarisation", "summary", "summaries", "summarizing"):
        cursor = "*"
        while cursor:
            url = ("https://api.crossref.org/works?" + urllib.parse.urlencode(
                {"query.title": term, "filter": "prefix:10.1145,from-pub-date:2016-01-01", "rows": 1000,
                 "select": "DOI,title,container-title,issued,abstract,type", "cursor": cursor}))
            msg = json.loads(get(url)).get("message", {})
            items = msg.get("items", [])
            for it in items:
                title = " ".join((it.get("title") or [""])[0].split())
                cont = " ".join(it.get("container-title") or [])
                if "summar" not in title.lower() or "multimedia" not in cont.lower() or it["DOI"] in seen:
                    continue
                seen.add(it["DOI"])
                out.append({"openalex": None, "doi": it["DOI"].lower(), "arxiv": None, "title": title,
                            "abstract": re.sub(r"<[^>]+>", " ", it.get("abstract") or "").strip(),
                            "year": ((it.get("issued") or {}).get("date-parts") or [[None]])[0][0], "venue": cont,
                            "type": it.get("type")})
            cursor = msg.get("next-cursor") if len(items) == 1000 else None
            time.sleep(1)
    return out


def dblp_scan(venue_query, label):
    out = []
    url = "https://dblp.org/search/publ/api?" + urllib.parse.urlencode({"q": f"summar {venue_query}", "format": "json", "h": 1000})
    hits = (((json.loads(get(url)).get("result") or {}).get("hits") or {}).get("hit")) or []
    for h in hits:
        info = h.get("info", {})
        year = int(info.get("year", 0) or 0)
        if year < 2016 or "summar" not in (info.get("title") or "").lower():
            continue
        out.append({"openalex": None, "doi": info.get("doi"), "arxiv": None, "title": (info.get("title") or "").rstrip("."),
                    "abstract": "", "year": year, "venue": info.get("venue"), "type": info.get("type"), "dblp": info.get("url")})
    return out


def main():
    old_path, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    today = datetime.date.today().isoformat()
    log, records = [], {}

    def add(qid, recs):
        log.append((qid, len(recs)))
        for r in recs:
            key = (r["doi"] or "").lower() or (r["arxiv"] or "") or norm_title(r["title"])
            if key in records:
                records[key]["queries"].append(qid)
            else:
                r["queries"] = [qid]
                records[key] = r
        print(qid, len(recs), flush=True)

    if openalex_key() or "--openalex" in sys.argv:
        for qid, g in GROUPS.items():
            add("OpenAlex " + qid, openalex(f"{TASK} AND {g}", today))
        for qid, q in EXTRA.items():
            add("OpenAlex " + qid, openalex(q, today))
    else:
        log.append(("OpenAlex: skipped (set OPENALEX_API_KEY and run again)", 0))
    for qid, g in ARXIV.items():
        add("arXiv " + qid, arxiv(f"{ARXIV_TASK} AND {g}"))
    add("ECCV archive (ecva.net) titles", ecva_scan())
    add("Crossref ACM Multimedia titles", crossref_acm_mm())

    old = [json.loads(l) for l in open(old_path, encoding="utf-8")]
    old_keys = set()
    for r in old:
        for k in ((r.get("doi") or "").lower(), r.get("arxiv") or "", norm_title(r.get("title"))):
            if k:
                old_keys.add(k)
    new = [r for r in records.values()
           if not ({(r["doi"] or "").lower(), r["arxiv"] or "", norm_title(r["title"])} - {""}) & old_keys]
    with open(os.path.join(out, "all_records.jsonl"), "w", encoding="utf-8") as f:
        for r in records.values():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(out, "new_records.jsonl"), "w", encoding="utf-8") as f:
        for r in new:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(out, "search_log.csv"), "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([("date", today), ("query", "records")] + log +
                                [("total after deduplication", len(records)), ("new against the first search", len(new))])
    print("total", len(records), "new", len(new))


if __name__ == "__main__":
    main()
