# GenSum: What Do Generative Video Summarizers Generate?

Official code and literature-search data of the paper below.

> **Paper:** *What Do Generative Video Summarizers Generate? A Critical Survey and a Unified Reproduction Study.*
> Milad Mirjalili, Enrique Alegre, Manuel Castejón Limas, Andrés Carofilis, Alicia Martínez-Mendoza.
> A link to the preprint will be added here.

## Overview

**The question.** Generative models enter video summarization at four points of the extractive pipeline: as a
training signal, as a distributional predictor of importance scores, as an output generator that writes ratings,
indices or text, and as a generator of new visual content. Each role comes with a claim about what generation adds.

![The four roles of generation, relative to the extractive pipeline](assets/overview_roles.png)

*The four roles of generation relative to the extractive pipeline (gray boxes). Dashed: no method evaluated on a
summarization benchmark.*

**The reproduction.** This repository runs eleven generative summarizers, one reward-based and four discriminative
references under one protocol: the same five splits of TVSum and SumMe, the same shots, knapsack and references, one
unified evaluator, three seeds (three prompts for the zero-shot models), and checkpoint rules declared before the runs
(`configs/RULES.md`). It also evaluates the released VTSUM-BLIP model on VideoXum, with text floors for its captions.

![Agreement with the annotators against performance over random selection](assets/results_por_tau.png)

*Kendall's τ against the F-score relative to random selection (PoR), one point per method, for TVSum and SumMe
(Fig. 3 of the paper). Gray band: range of the four discriminative references.*

**The literature search.** `literature_search/` holds the query strings, the number of records of each query, the
decision and the reason for every screened record, and the notes of the full-text reading (Section S3 of Online Resource 1 of the paper).

## Methods

| Role | Methods |
|---|---|
| Training signal | SUM-GAN-AAE (with and without the adversary), AC-SUM-GAN, H-SMAE |
| Distributional predictor | SummDiff, Shang et al. (our DDPM reimplementation, with and without warm start) |
| Output generator | LLMVS, direct LLM ratings, Qwen2.5-VL-7B and 32B, LLaVA-OneVision-7B (zero-shot), VTSUM-BLIP (VideoXum) |
| Reward-based reference | DR-DSN |
| Discriminative references | VASNet, PGL-SUM, CSTA, VideoSAGE |

The original repositories are cloned at pinned commits and patched by `third_party_patches/apply_patches.py`
(seeding, score export, per-epoch capture, compatibility with current libraries); our reimplementation of Shang et
al. is in `baselines/ddpm_shang/`.

## Installation

Linux (or WSL2 on Windows) with an NVIDIA GPU, Python 3.11 or newer, `git`, `curl`, and `make`. The paper used one
A100 40 GB per run. GPU memory needed:

| Part | GPU memory |
|---|---|
| Trained methods (DR-DSN, GANs, H-SMAE, SummDiff, DDPM, discriminative references), LLMVS training | 8 GB |
| Qwen2.5-VL-7B, LLaVA-OneVision-7B (bf16) | 24 GB |
| Qwen2.5-VL-32B (4-bit), LLMVS embeddings (LLaVA-1.5-7B and Llama-2-13B-chat) | 40 GB |
| VideoXum evaluation (VTSUM-BLIP) | 16 GB |

The evaluator, the checkpoint rules and every analysis script run on CPU.

```bash
make setup          # .venv with the pinned dependencies
make third-party    # clone the 12 original repositories at pinned commits and apply the patches
make data-links     # link the datasets into the clones (set GSB_DATA_ROOT, default ./datasets)
make envs           # .venv-mllm (Qwen2.5-VL, LLaVA-OneVision), .venv-llmvs and .venv-videoxum (Python 3.8, via uv)
make assets         # model weights and VideoXum data (Llama-2-13B-chat is gated: accept its license first)
make check          # gate: the evaluator reproduces the oracle F1 anchors of TVSum and SumMe
```

`make all` runs these steps in order. If torch reports `libcudart.so: cannot open shared object file` on a GPU
node, run `source scripts/cuda_env.sh` first; it puts the NVIDIA libraries bundled in the venv on `LD_LIBRARY_PATH`.

## Data

The datasets are not part of this repository. Keep them under one data root and export it as `GSB_DATA_ROOT`:

```
<data root>/
├── tvsum/        data/eccv16_dataset_tvsum_google_pool5.h5, data/ydata-tvsum50-anno.tsv, video/
├── sumMe/        eccv16_dataset_summe_google_pool5.h5, videos/
└── ActivityNet/  captions/ (ActivityNet Captions, for the VideoXum text floors)
```

- **TVSum and SumMe**: the GoogLeNet pool5 feature files (`eccv16_dataset_*_google_pool5.h5`) distributed with
  [PGL-SUM](https://github.com/e-apostolidis/PGL-SUM) and [DSNet](https://github.com/li-plus/DSNet); the videos and the
  TVSum annotations from the [TVSum release](https://github.com/yalesong/tvsum) and the original SumMe release
  (Gygli et al., ECCV 2014). The videos are needed only by the zero-shot MLLMs and the LLMVS embeddings.
- **VideoXum**: annotations and features are downloaded by `make assets-videoxum` from the
  [VideoXum release](https://github.com/jylins/videoxum).

The five canonical folds and the validation carve-outs are included in `configs/splits/`.

## Quickstart

```bash
export GSB_REPO="$PWD" GSB_DATA_ROOT=/path/to/datasets
bash baselines/run_method.sh dr_dsn tvsum 0                 # train and test one method, one seed, five splits
.venv/bin/python eval/collect.py --repo . --data_root "$GSB_DATA_ROOT" --score_norm none --out_name RESULTS_none
```

`GSB_SMOKE=1 bash baselines/run_method.sh <method> tvsum 0` runs one split for a few epochs, as an end-to-end check.

## Reproducing the results

[`docs/REPRODUCING.md`](docs/REPRODUCING.md) lists every run of the paper, the zero-shot and VideoXum evaluations,
and the script behind each table and figure.

The frame scores of every method behind the tables are attached to the release
[`v1.0-ijcv`](https://github.com/MiladMirj/gensum/releases/tag/v1.0-ijcv) (`gensum_frame_scores.tar.xz`, 40 MB);
[`docs/PREDICTIONS.md`](docs/PREDICTIONS.md) describes their format and how to re-score them.

## Repository layout

```
eval/                 unified evaluator, export to the common prediction format, results collector, checkpoint rules
baselines/            run_method.sh, DDPM reimplementation, LLMVS, zero-shot MLLMs, VideoXum
third_party_patches/  patches and data links for the original repositories
analysis/             analyses behind the tables and figures of the paper
configs/              splits, declared checkpoint rules, published reference values
literature_search/    queries, criteria, screened records, and search scripts
docs/                 reproduction guide and format of the released frame scores
scripts/              CUDA library helper for GPU nodes
```

## Citation

```bibtex
@article{mirjalili2026gensum,
  title   = {What Do Generative Video Summarizers Generate? A Critical Survey and a Unified Reproduction Study},
  author  = {Mirjalili, Milad and Alegre, Enrique and Castej{\'o}n Limas, Manuel and Carofilis, Andr{\'e}s and Mart{\'i}nez-Mendoza, Alicia},
  year    = {2026},
  note    = {Under review}
}
```

## Acknowledgements

The reproduction builds on the released code of DR-DSN, SUM-GAN-AAE, AC-SUM-GAN, H-SMAE, SummDiff, LLMVS, VideoXum,
PGL-SUM, CSTA, VASNet and GraVi-T (VideoSAGE); each keeps its own license in its repository.

## License

MIT, see [LICENSE](LICENSE).
