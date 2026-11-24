# Splits

- `<ds>_splits.json`: the five canonical folds distributed with PGL-SUM (TVSum tests 34 of its 50 videos, SumMe 18 of
  25). Every method is tested on these folds.
- `<ds>_val_splits.json`, `<ds>_full_splits.json`: the earlier 10% carve-out (SummDiff and our DDPM, validation-
  selected runs) and the whole training set in SummDiff's format (the last-epoch runs).
- `<ds>_splits_val20.json`: SumForge's validation carve-out, **copied unchanged** from SumForge commit 100a56b,
  `src/sumforge/data/splits/<ds>_splits_val20.json` (generated there by `scripts/write_val_splits.py`). Each fold
  keeps the canonical test videos and moves 20% of its training videos to `val_keys` (8 TVSum, 4 SumMe). Both papers
  select on this same carve-out (configs/RULES.md). Do not edit; sha256 prefixes: tvsum 121ea7eb72e7fbe9,
  summe 21eaa061452c3dbd.
- `<ds>_val20_traintest_splits.json`, `<ds>_val20_summdiff_splits.json`: the same carve-out in the two forms the
  repositories read, written and checked by `make_val20_variants.py`.
- `smoke/`: one fold, for the smoke runs.
