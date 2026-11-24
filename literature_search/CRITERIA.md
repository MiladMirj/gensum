# Eligibility criteria

**Include (I).** A record is included if it presents a method that summarizes videos, contains a generative model,
uses the visual content of the video, and reports a quantitative evaluation of its summaries. A captioner or a
language model that generates text counts as a generative model, also when its text only feeds a frame scorer. A
frozen encoder used only to extract features does not. Reconstruction counts when a decoder regenerates frames or
features; it does not count when the "reconstruction" is a distance between embeddings, when an autoencoder only
extracts features for clustering or for a separate classifier, or when reconstruction only regularizes a supervised
embedding. A discriminator that only compares generated with human summaries does not count either.

**Adjacent (A).** Moment retrieval, highlight detection, temporal action detection, video generation and editing,
and trailer, teaser, or thumbnail generation. Recorded to draw the boundaries of the roles, not counted.

**Exclude.**

| Code | Reason |
|---|---|
| E1 | another task (including keyframe selection for video LLMs, video retrieval, and captioning evaluated only as captioning) |
| E2 | no generative model |
| E3 | survey or review |
| E4 | dataset or benchmark without a new method |
| E5 | not an English research article (also tables of contents and whole proceedings volumes) |
| E6 | uses only the transcript or the audio track |
| E7 | no quantitative evaluation of the summaries |
| E8 | not a research paper (thesis, student report, retracted article, unverifiable references) |

**Undecided.** Not decidable from title and abstract (mostly no abstract available); decided on the full text.
