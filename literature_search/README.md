# Literature search

The systematic search behind the survey (Section 2.4 and Section S3 of Online Resource 1 of the paper): the query strings, the number of
records of each query, the decision and the reason for every record, and the notes of the full-text reading.

| File | Content |
|---|---|
| `QUERIES.md` | Query strings, search dates, and record counts of both rounds |
| `CRITERIA.md` | Eligibility criteria (I, A, E1 to E8) |
| `data/records.csv` | One row per screened record with its decisions (see below) |
| `data/prisma_counts.json` | Counts of the PRISMA 2020 flow diagram (Fig. S1 of Online Resource 1) |
| `scripts/` | Search and merge scripts, and the PRISMA diagram |

## Rounds

1. **First round (10 October 2026).** OpenAlex (titles and abstracts), arXiv (abstracts), and the CVPR, ICCV and
   WACV titles of the CVF Open Access archive. 2,223 records, 1,381 after deduplication by DOI, arXiv identifier and
   normalized title.
2. **Second round (19 and 20 November 2026).** Scopus, IEEE Xplore, a re-run of the first-round queries, and the
   ECCV (ECVA archive) and ACM Multimedia (Crossref) titles. 467 new records after deduplication and after keeping
   only IEEE Xplore records whose title, abstract or author keywords contain the terms.

## `data/records.csv`

| Column | Meaning |
|---|---|
| `id` | Record identifier |
| `search_round` | `first`, `widened` (second round), or a paper listed inside a proceedings-volume record |
| `title`, `year`, `venue` | Bibliographic data |
| `title_abstract_decision`, `title_abstract_criterion` | Screening on title and abstract: include, adjacent, exclude, not decided, duplicate; criterion code |
| `after_screening` | What followed: already in the survey, other version of the same work, read in full, or (two records) judged from the abstract because the full text could not be retrieved |
| `final_decision`, `final_criterion` | Final decision and criterion |
| `role`, `output` | For the 166 eligible works: the role of generation (training signal, distributional predictor, output generator; Section 2.3 of the paper; methods whose generated text or images only condition the selection are outside the four roles, as in Section 6.2; the closest cases of Section 7 are marked) and the output (selection only, text only, text + selected frames) |
| `survey_bibkey` | Citation key in the paper, for records the paper cites |
| `note` | Reason for the decision, and notes of the full-text reading |

## Scripts

```bash
# first round: OpenAlex, arXiv, CVF titles -> <out>/records.jsonl and <out>/queries.md
python literature_search/scripts/literature_search.py --out results/litsearch

# second round: re-run of the queries plus ECCV and ACM MM titles, new records against the first round
python literature_search/scripts/rerun_search.py results/litsearch/records.jsonl <round2>/rerun_all

# merge the IEEE Xplore and Scopus CSV exports (<round2>/raw/ieee_*.csv, scopus_*.csv) with the re-run
python literature_search/scripts/merge_widen.py results/litsearch/records.jsonl <round2> <round2>/merged

# PRISMA 2020 flow diagram
python literature_search/scripts/prisma_diagram.py literature_search/data/prisma_counts.json prisma_flow.pdf
```

OpenAlex needs a free API key beyond a small daily budget; the scripts read it from `OPENALEX_API_KEY`. An optional
contact address for the OpenAlex polite pool is read from `OPENALEX_MAILTO`. Scopus and IEEE Xplore exports require
institutional access and are not redistributed; the query strings in `QUERIES.md` reproduce them.
