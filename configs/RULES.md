# Checkpoint rules of the survey's reproduction (declared 5 Nov 2026, before job24, job25 and job26 ran)

Agreed with the SumForge project (SumForge commit 100a56b). Nothing in this file may be changed after the runs start;
a later change is added below as a dated amendment, with its reason.

## 1. The main rule, every method: `pema`

- The prediction EMA of SumForge: the predictions of every saved epoch, weighted by 0.9 ** (age in epochs) and
  normalized, read at the last epoch of the method's own epoch budget. Label-free; uses every training video.
- Implementation: `eval/rules.py`, `prediction_ema`, copied unchanged from SumForge (`src/sumforge/train/selection.py`
  at 100a56b) and checked against SumForge's own function and test cases to 1e-9 (`eval/test_rules.py`, also run by
  job27; first result 5 Nov: 2000 random cases, difference 0, same chosen epoch in every case).
- Epoch budgets (each recipe's own): DR-DSN 60; SUM-GAN-AAE (with and without the adversary) and AC-SUM-GAN 100;
  H-SMAE 300; SummDiff 200 (TVSum) and 45 (SumMe); our DDPM 300; LLMVS 200; VASNet 300; PGL-SUM 200; CSTA 100;
  VideoSAGE 50 (TVSum) and 40 (SumMe).
- Runs: `<m>_cap` (job24; LLMVS: `llmvs_cap`, job26), the recipe of each method on the canonical folds with every
  epoch's test predictions captured (`GSB_CAPTURE`); SUM-GAN-AAE, its ablation, AC-SUM-GAN and PGL-SUM keep their
  existing runs, which wrote every epoch themselves. The zero-shot methods have one prediction, a trajectory of
  length one, so the rule returns it.
- Every rule for a method (pema, last epoch, oracle) is read from the SAME runs.
- Approximation: our DDPM captures its last 60 epochs only (its prediction is the mean of 5 samples, which is costly
  to repeat for 300 epochs). The omitted epochs carry 0.9 ** 60 = 0.18% of the weight. Its oracle bound covers the
  captured epochs only. Both are stated in the paper.

## 2. The second rule, supervised methods only: `val_pema`

- Methods: SummDiff, LLMVS, VASNet, PGL-SUM, CSTA, VideoSAGE. Not our DDPM: its test tau stays within about 0.05 of
  zero at every saved epoch (CHECKPOINT_RULES.md, oracle), so no rule can change its conclusions.
- Carve-out: SumForge's `configs/splits/<ds>_splits_val20.json` (copied unchanged; 8 TVSum and 4 SumMe validation
  videos per fold, the same for every method and seed; the test videos are the canonical ones). Runs `<m>_val20`
  (job25; LLMVS `llmvs_val20`, job26): the recipe trained on the remaining training videos, every epoch scoring the
  validation and the test videos (`configs/splits/<ds>_val20_traintest_splits.json`, one "test" list; SummDiff:
  its own validation loader, `<ds>_val20_summdiff_splits.json`). The repositories' own selections on that list are
  ignored.
- One recipe change is forced by the carve-out: PGL-SUM's batch is its whole training set (40 TVSum / 20 SumMe
  videos, one update per epoch), and with 32 / 16 training videos that batch would give zero updates
  (int(n_train / batch)); on the carve-out its batch is the whole training set again (32 / 16).
- Rule (SumForge's `val_pema`, `eval/rules.py`: `smooth_curve`, `val_pema_epoch`, copied unchanged): per fold, the
  selection point of every validation video at every epoch (a non-finite prediction gives NaN, a constant one 0),
  `np.nanmean` over the fold's validation videos = the curve; the curve smoothed with the same 0.9 decay; the
  EARLIEST epoch of the smoothed maximum; the test prediction is `prediction_ema` of the test trajectory at that
  epoch. No finite smoothed value: the run is diverged under the rule.
- Selection point: TVSum, Kendall tau against each annotator, averaged (A_tau, as SumForge); SumMe, Kendall tau
  against the consensus of the user scores (B_tau), the point the survey reports. SumForge selects SumMe on binarized
  B_tau; the rule name carries its point (`val_pema:B_tau` here), so the two numbers are always labelled.

## 3. Unsupervised methods

`pema` only, plus a method's own label-free rule where its code has one (AC-SUM-GAN's rule from its training logs,
`ac_sum_gan_trainsel`). Never a selection that reads labels.

## 4. Diagnostics, never used to rank a method

- The last epoch (`__final`), from the same runs as `pema`.
- Each method's own rule, tagged with the data it selects on: the test fold for H-SMAE, LLMVS, CSTA, VASNet and
  VideoSAGE (`<m>_besttest`); SumForge's notes on SummDiff's default and PGL-SUM's training-loss rule apply.
- The oracle (`__oracle`): the saved epoch with the highest mean test tau. It reads the test annotations; an upper
  bound for any rule over the same epochs.
- The selected epoch of every fold and seed: `results/RULES_APPLIED.md`, `results/rule_selections.json`.

## 5. Divergence

A prediction that holds a non-finite value under a rule is counted and scored as constant (tau = rho = 0), the
survey's convention for non-finite predictions. No earlier epoch replaces it (the survey's former "last finite
epoch" for SUM-GAN-AAE is dropped). SumForge counts such a run and leaves it out of the rule's mean instead; the
difference is recorded on both sides, so SUM-GAN-AAE's rows differ between the two papers in a documented way.

## 6. When the two rules agree, and which claims are stated

- Every comparison is declared in `analysis/paired_bootstrap.py` (`RULE_PAIRS`, a separate random stream, so the
  earlier intervals are unchanged): one paired difference per test video (mean over seeds and splits), 95%
  bootstrap interval over videos (10,000 resamples), two-sided Wilcoxon signed-rank test, raw scores.
- Verdict of a comparison A vs B: "A above B" or "A below B" when the interval excludes zero AND p < 0.05;
  otherwise "not resolved". (The paper already treats an interval that excludes zero with p = 0.11 as not
  established.)
- A method's level is its comparison with random selection (`floor:random`: per video, the expected F1 of uniform
  random scores over 100 draws; tau 0).
- A claim is stated only when `pema` and `val_pema` give the same verdict. Where they differ, the paper prints both
  numbers and says that the result depends on early stopping. Methods without the second rule (unsupervised, our
  DDPM, zero-shot) are judged under `pema`, with the oracle as the bound.
- Declared comparisons, under both rules where both exist: each method vs random selection; LLMVS vs SummDiff,
  LLMVS vs VideoSAGE, SummDiff vs VideoSAGE, LLMVS vs CSTA, SummDiff vs CSTA; the three zero-shot Qwen2.5-VL rows vs
  CSTA. Under `pema`: SUM-GAN-AAE vs its no-adversary ablation, LLMVS vs its direct LLM ratings, SummDiff vs our
  DDPM, our DDPM vs no warm start. The effect of the rule: `val_pema` vs `pema` on the same carve-out runs, and the
  two rules as reported.

## 7. Two checkpoint conventions in the paper

The sampling analysis (RQ3) draws its 20 samples per video from the LAST epoch of the job24 runs: sampling needs one
network, and pema averages predictions, not networks. SummDiff trained on individual TVSum annotators stays at its
last epoch (job21; 15 h per seed). The methods section states both.

## 8. Checks before the full runs

`results/CAPTURE_SMOKE.md` (job_capture_smoke + job26 smoke + job27 with GSB_SMOKE=1), for every capture run:
(1) the captured epochs are exactly the recipe's; (2) every validation and test video is in every epoch, with one
score per sampled frame; (3) the last captured epoch equals the run's own last-epoch export; (4) the run with the
capture ends where the same recipe without it ends.

Local CPU smoke, 5 Nov, before the push (everything but LLMVS, which needs the cluster's environment):
- Checks 1 and 2 pass for all 13 runs (the `_val20` runs score all 9 validation and test videos every epoch).
- Check 3 is exact (difference 0) for every run except our DDPM, whose capture draws 5 new samples per epoch (its
  rules read only the capture); reported, not judged.
- Check 4 is exact (difference 0) for DR-DSN, SummDiff, both DDPMs, VASNet, CSTA and VideoSAGE. H-SMAE is exempt:
  two runs WITHOUT the capture already differ (up to 1.0 in its normalized shot scores), because it builds its
  network before it sets the seed and PyTorch 2.14 starts each process from a random seed; its capture only reads
  the scores of its own test pass. Its three repetitions are therefore three random initializations, as in the
  earlier runs.
- `analysis/apply_rules.py` on the smoke runs: 22 split-runs, no error, contiguous epochs, a `val_pema` epoch chosen
  on every carve-out run.

Cluster GPU smoke, 5 Nov (jobs 74550-74553, branch results-5november-smoke), before job24-job26: every job OK; the
rule copy matches SumForge's code on the cluster (difference 0). 14 of 15 runs pass all four checks, LLMVS included
(both runs: 2 epochs, every video in every pass, last capture equal to its own export). The one CHECK is VideoSAGE's
check 4: with and without the capture its final prediction differs by 2.1e-3 on the GPU, against exactly 0 on the CPU;
its graph layers accumulate on the GPU in a non-fixed order, and its capture keeps the scores of the validation pass
that it runs anyway. SummDiff differs by 7.5e-8 on the GPU for the same reason. Accepted; the full runs start.

## 9. Expected outcomes, written before the runs (predictions to be checked, not used for any decision)

- E1: on TVSum, `val_pema` and `pema` differ by less than about 0.015 tau for the methods that train stably
  (SumForge: CSTA, PGL-SUM, VideoSAGE), and by more for those whose test tau falls late in training (expected:
  SummDiff, whose test tau peaks near epoch 80 of 200, and VASNet).
- E2: on SumMe (4 validation videos per fold), `val_pema` is mostly noise.
- E3: SUM-GAN-AAE, its ablation, AC-SUM-GAN, H-SMAE and DR-DSN stay near tau = 0 under `pema` (on TVSum the
  oracle bound of the three adversarial models is below 0.04, and H-SMAE's test-selected epoch reaches 0.092).
- E4: LLMVS stays at or above the discriminative references on TVSum under both rules; whether SummDiff is below
  them depends on the rule.

## Amendment 1 (7 Nov 2026, after job24-job27 ran, before any rule result entered the paper)

- Missing runs: job24 tasks 24-26 (`ddpm_shang_noinit_cap`, TVSum, seeds 0-2) reached the 12 h limit. job24b (75207)
  trained split 3 of each seed again and then ended without training split 4 (a shell error, see the header of
  `cluster/job24b_ddpm_noinit_resume.sbatch`), so the first results (branch results-0711-new) hold 12 of its 15 TVSum
  split-runs and no RQ3 samples for it on TVSum. The missing splits are trained with the same arguments
  (`submit_all.sh rules-finish`); no rule, recipe or other run changes.
- Bootstrap streams: the rule comparisons (section 6) shared one random generator, whose draws depend on the number
  of videos of every comparison before them, so completing the DDPM above would have moved every later interval by
  Monte Carlo noise. Each comparison, dataset and metric now has its own generator (seed + 3, crc32 of the pair and
  dataset, metric). Means and Wilcoxon p are unchanged; the declared verdict rule is unchanged.
- RQ3 pair: section 7 draws the RQ3 samples of SummDiff from the last epoch of its job24 run, so the comparison with
  SummDiff on the individual annotators (job21, last epoch) is added on that run (`RQ3_PAIRS`); the earlier pair with
  the job20 run stays.
- Training check: the capture smoke log (gsb-capsmoke) had replaced the 60-epoch records of DR-DSN on SumMe seed 0,
  splits 0 and 1 (diagnostic only; the predictions come from preds/); it is now skipped.

## Amendment 2 (8 Nov 2026, after the complete results of branch results-0811-complete, before any rule result entered the paper)

Wording and presentation only; no rule, run or verdict changes.
- Where `pema` and `val_pema` give different verdicts, the paper says that the result depends on the checkpoint
  protocol, not on early stopping: the `val_pema` runs (`<m>_val20`) train on 32 TVSum or 16 SumMe videos per fold,
  the `pema` runs on 40 or 20, so the two rules as reported also differ in the training set. "Depends on early
  stopping" is written only where the same carve-out runs show the effect (`val_pema` vs `pema` on `<m>_val20`), as
  for SummDiff vs VideoSAGE on TVSum (SummDiff +0.040, VideoSAGE +0.007, not resolved).
- Only the comparisons declared in section 6 are stated as claims. LLMVS was not declared against VASNet or PGL-SUM,
  so the paper says that LLMVS is above VideoSAGE (the strongest reference under both rules) and CSTA, not above every
  reference.
- A verdict reached with p between 0.04 and 0.05 among the many uncorrected comparisons with random selection is called
  borderline in the text (our DDPM without warm start on SumMe, tau +0.066, p = 0.048).
- Presentation: the main table reports `pema` for every method; the `val_pema` runs appear in a table of their own in the
  Online Resource (last epoch, `pema`, `val_pema`, the paired same-run gain, the oracle bound), compared only within that
  table. Spearman rho moves to the Online Resource for both datasets: on the `pema` rows of the main table it orders the
  methods as tau does on TVSum, and on SumMe it swaps only PGL-SUM and VASNet, whose tau differs by 0.0005.
