# Search queries and record counts

## First round (10 October 2026)

Publication dates from 1 January 2016. OpenAlex queries search titles and abstracts; arXiv queries search abstracts.

| source | query id | query | records |
|---|---|---|---|
| OpenAlex | G1 adversarial | `("video summarization" OR "video summarisation" OR "video summary" OR "video summaries" OR "video skim" OR "video-to-text summarization" OR "keyframe selection" OR "key frame selection") AND ("generative adversarial" OR GAN OR adversarial)` | 87 |
| OpenAlex | G2 variational / autoencoder | `("video summarization" OR "video summarisation" OR "video summary" OR "video summaries" OR "video skim" OR "video-to-text summarization" OR "keyframe selection" OR "key frame selection") AND ("variational autoencoder" OR VAE OR autoencoder OR "masked autoencoder" OR reconstruction)` | 231 |
| OpenAlex | G3 diffusion / flow | `("video summarization" OR "video summarisation" OR "video summary" OR "video summaries" OR "video skim" OR "video-to-text summarization" OR "keyframe selection" OR "key frame selection") AND (diffusion OR denoising OR "score-based" OR "flow matching")` | 45 |
| OpenAlex | G4 autoregressive / language model | `("video summarization" OR "video summarisation" OR "video summary" OR "video summaries" OR "video skim" OR "video-to-text summarization" OR "keyframe selection" OR "key frame selection") AND ("large language model" OR LLM OR "language model" OR "vision-language" OR "multimodal large language model" OR GPT OR autoregressive OR captioning OR "encoder-decoder" OR "sequence-to-sequence")` | 401 |
| OpenAlex | G5 generative (generic) | `("video summarization" OR "video summarisation" OR "video summary" OR "video summaries" OR "video skim" OR "video-to-text summarization" OR "keyframe selection" OR "key frame selection") AND (generative OR generation)` | 463 |
| OpenAlex | G6 multimodal / abstractive summarization of videos | `("multimodal summarization" OR "multi-modal summarization" OR "multimodal abstractive summarization" OR "abstractive summarization") AND (video OR videos)` | 151 |
| OpenAlex | B1 visual synthesis | `("video summarization" OR "video summarisation" OR "video summary" OR "video summaries" OR "video skim" OR "video-to-text summarization" OR "keyframe selection" OR "key frame selection") AND ("video generation" OR "text-to-video" OR synthesized OR synthesis)` | 116 |
| OpenAlex | B2 audio output | `("video summarization" OR "video summarisation" OR "video summary" OR "video summaries" OR "video skim" OR "video-to-text summarization" OR "keyframe selection" OR "key frame selection") AND (audio OR speech OR spoken OR narration)` | 361 |
| OpenAlex | B3 temporal targets (context) | `("moment retrieval" OR "highlight detection" OR "temporal grounding" OR "temporal action detection") AND (diffusion)` | 34 |
| arXiv API | A1 adversarial | `(abs:"video summarization" OR abs:"video summarisation" OR abs:"video summary") AND (abs:adversarial OR abs:GAN)` | 13 |
| arXiv API | A2 variational / autoencoder | `(abs:"video summarization" OR abs:"video summarisation" OR abs:"video summary") AND (abs:autoencoder OR abs:variational OR abs:reconstruction)` | 22 |
| arXiv API | A3 diffusion / flow | `(abs:"video summarization" OR abs:"video summarisation" OR abs:"video summary") AND (abs:diffusion OR abs:denoising)` | 10 |
| arXiv API | A4 autoregressive / language model | `(abs:"video summarization" OR abs:"video summarisation" OR abs:"video summary") AND (abs:"language model" OR abs:LLM OR abs:"vision-language" OR abs:autoregressive)` | 49 |
| arXiv API | A5 generative (generic) | `(abs:"video summarization" OR abs:"video summarisation" OR abs:"video summary") AND (abs:generative)` | 203 |
| CVF Open Access | CVPR 2016 | titles containing "summar" | 3 |
| CVF Open Access | CVPR 2017 | titles containing "summar" | 5 |
| CVF Open Access | CVPR 2018 | titles containing "summar" | 3 |
| CVF Open Access | CVPR 2019 | titles containing "summar" | 2 |
| CVF Open Access | CVPR 2020 | titles containing "summar" | 0 |
| CVF Open Access | CVPR 2021 | titles containing "summar" | 0 |
| CVF Open Access | CVPR 2022 | titles containing "summar" | 2 |
| CVF Open Access | CVPR 2023 | titles containing "summar" | 1 |
| CVF Open Access | CVPR 2024 | titles containing "summar" | 5 |
| CVF Open Access | CVPR 2025 | titles containing "summar" | 2 |
| CVF Open Access | CVPR 2026 | titles containing "summar" | 2 |
| CVF Open Access | ICCV 2017 | titles containing "summar" | 2 |
| CVF Open Access | ICCV 2019 | titles containing "summar" | 1 |
| CVF Open Access | ICCV 2021 | titles containing "summar" | 2 |
| CVF Open Access | ICCV 2023 | titles containing "summar" | 1 |
| CVF Open Access | ICCV 2025 | titles containing "summar" | 1 |
| CVF Open Access | WACV 2020 | titles containing "summar" | 0 |
| CVF Open Access | WACV 2021 | titles containing "summar" | 1 |
| CVF Open Access | WACV 2022 | titles containing "summar" | 1 |
| CVF Open Access | WACV 2023 | titles containing "summar" | 3 |
| CVF Open Access | WACV 2024 | titles containing "summar" | 0 |
| CVF Open Access | WACV 2025 | titles containing "summar" | 0 |
| CVF Open Access | WACV 2026 | titles containing "summar" | 0 |

Records retrieved over all queries: 2223. After deduplication (DOI, arXiv id, normalized title): 1381.

## Second round (19 and 20 November 2026)

### Re-run of the first-round queries, ECCV and ACM Multimedia title scans

| query | records |
|---|---|
| OpenAlex G1 adversarial | 79 |
| OpenAlex G2 variational / autoencoder | 227 |
| OpenAlex G3 diffusion / flow | 37 |
| OpenAlex G4 autoregressive / language model | 336 |
| OpenAlex G5 generative (generic) | 436 |
| OpenAlex B1 visual synthesis | 80 |
| OpenAlex B2 audio output | 334 |
| OpenAlex G6 multimodal / abstractive summarization of videos | 145 |
| OpenAlex B3 temporal targets (context) | 30 |
| arXiv A1 adversarial | 13 |
| arXiv A2 variational / autoencoder | 22 |
| arXiv A3 diffusion / flow | 10 |
| arXiv A4 autoregressive / language model | 50 |
| arXiv A5 generative (generic) | 204 |
| ECCV archive (ecva.net) titles | 6 |
| Crossref ACM Multimedia titles | 82 |
| total after deduplication | 1571 |
| new against the first search | 172 |

### IEEE Xplore (Command Search, years 2016 to 2026)

Every query except I8 is the block `T` AND one block below. IEEE Xplore searches all metadata fields, so only
records whose title, abstract or author keywords contain the terms were kept (`scripts/merge_widen.py`).

`T` = `("All Metadata":"video summarization" OR "All Metadata":"video summarisation" OR "All Metadata":"video summary" OR "All Metadata":"video summaries" OR "All Metadata":"video skim" OR "All Metadata":"keyframe selection" OR "All Metadata":"key frame selection")`

| query | block after `T AND` | records |
|---|---|---|
| I1 adversarial | `("All Metadata":"generative adversarial" OR "All Metadata":GAN OR "All Metadata":adversarial)` | 267 |
| I2 variational / autoencoder | `("All Metadata":"variational autoencoder" OR "All Metadata":VAE OR "All Metadata":autoencoder OR "All Metadata":reconstruction)` | 265 |
| I3 diffusion / flow | `("All Metadata":diffusion OR "All Metadata":denoising OR "All Metadata":"flow matching")` | 110 |
| I4 language models | `("All Metadata":"large language model" OR "All Metadata":LLM OR "All Metadata":"language model" OR "All Metadata":"vision-language" OR "All Metadata":GPT OR "All Metadata":captioning OR "All Metadata":"encoder-decoder")` | 1690 |
| I5 generative | `("All Metadata":generative OR "All Metadata":generation)` | 1656 |
| I6 visual synthesis | `("All Metadata":"video generation" OR "All Metadata":"text-to-video" OR "All Metadata":synthesis)` | 128 |
| I7 audio | `("All Metadata":audio OR "All Metadata":speech OR "All Metadata":narration)` | 935 |
| I8 multimodal / abstractive (no `T`) | `("All Metadata":"multimodal summarization" OR "All Metadata":"abstractive summarization") AND ("All Metadata":video)` | 570 |

I4 and I5 were exported in three year ranges (2016 to 2021, 2022 to 2024, 2025 to 2026), since an export stops at
1,000 records; the counts above are the sums.

### Scopus (Advanced search)

| query | string | records |
|---|---|---|
| S1 | `TITLE-ABS-KEY ( ( "video summarization" OR "video summarisation" OR "video summary" OR "video summaries" OR "video skim" OR "video-to-text summarization" OR "keyframe selection" OR "key frame selection" ) AND ( "generative adversarial" OR gan OR adversarial OR "variational autoencoder" OR vae OR autoencoder OR "masked autoencoder" OR reconstruction OR diffusion OR denoising OR "score-based" OR "flow matching" OR "large language model" OR llm OR "language model" OR "vision-language" OR "multimodal large language model" OR gpt OR autoregressive OR captioning OR "encoder-decoder" OR "sequence-to-sequence" OR generative OR generation OR "video generation" OR "text-to-video" OR synthesized OR synthesis OR audio OR speech OR spoken OR narration ) ) AND PUBYEAR > 2015` | 1083 |
| S2 | `TITLE-ABS-KEY ( ( "multimodal summarization" OR "multi-modal summarization" OR "multimodal abstractive summarization" OR "abstractive summarization" ) AND ( video OR videos ) ) AND PUBYEAR > 2015` | 128 |

### Merge

4,120 unique records after merging the exports (IEEE Xplore 3,268); 826 were already among the 1,381 records of
the first round; 2,827 IEEE Xplore records did not contain the terms in title, abstract or author keywords;
467 new records were screened. Totals per source as reported in the paper: IEEE Xplore 5,621, Scopus 1,211,
other sources 172.
