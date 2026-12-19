# Baseline Experiment Results

Every empirical measurement below traces to `data/results/` or a committed manifest under `datasets/`.

## Years-Floor CheckList (`encoder.floor_check`)

Measured on the five-year served bundle (`jobs-2026-11-03` split):

- **102 templated postings** (three titles × three phrasings at floors 0–10, plus three stating none): the cascade made zero wrong decisions. Every floor ≤ 5 read in reach at the F1 threshold, and every floor ≥ 6 was deferred or answered out of reach (12 of 45 read in reach at the F1 threshold alone and were left to Haiku by the cascade).
- **682 full-time temporal test postings** stating a floor beside "experience": raising each stated floor by five years lowered the margin by a median of 0.46, raised it on 209 postings, and moved 12 cascade decisions toward in reach, showing average rather than monotonic floor sensitivity.

After `ENTRY_FLOOR` narrowed to one year, `encoder.floor_check` expects floors ≤ 1 year in reach, so the five-year served bundle fails it until replaced.

## Three-Model Comparison (`evaluate.compare_models`, `jobs-2026-11-22`)

Evaluated on full-time rows of `jobs-2026-11-22` test and temporal test at dev-chosen thresholds, with 95% intervals over duplicate groups:

- **Title-level rows:** Out of reach in all but 1 of 289 test rows and 6 of 2,136 temporal rows. The title rule errs on 1 and 6, the bundle on 0 and 10, and the logistic baseline on 1 and 21.
- **Hard rows** (286 test with 218 in reach, 1,968 temporal with 1,510 in reach, where title-rule precision equals the base rates 0.762 and 0.767):
  - **Served bundle:** F1 **0.955** `[0.934, 0.973]` test and **0.950** `[0.941, 0.958]` temporal, leading the logistic baseline by `+0.064` `[0.038, 0.091]` test and `+0.062` `[0.051, 0.072]` temporal (36 vs 5 test, 253 vs 38 temporal, exact McNemar `p < 1e-6`). Precision at title-rule recall is 0.820 test and 0.839 temporal. This bundle trained on 5,884 rows frozen at 11-03 with 0 train overlap and 1 of 429 dev rows appearing in test.
  - **TF-IDF logistic baseline:** F1 **0.891** test and **0.888** temporal, leading the title rule by `+0.026` test and `+0.020` temporal, with precision at title-rule recall of 0.779 test and 0.772 temporal.
  - **Title rule:** F1 **0.865** test and **0.868** temporal.

## Policy Logistic Model (`baselines.policy_logistic`, `jobs-2026-11-22`)

Fits logistic regression on a cubic B-spline years floor (lower end of ranges, skipping counts > 15 and degree-equivalent years), a no-floor indicator, title level, and senior, graduate-degree, and new-grad body terms:

- **Hard-row F1:** **0.901** test (level with TF-IDF logistic, McNemar `p = 0.57`) and **0.917** temporal (`+0.028` over TF-IDF logistic, `-0.054` test and `-0.033` temporal relative to the served bundle).
- **Effects:** The curve drops 1.23 log-odds from 5 to 6 years, and the body-term odds ratios are 0.20 (senior words), 0.40 (graduate-degree words), and 4.06 (new-grad words).
- **Monotonicity check** (1,000 duplicate-group bootstrap draws): failed two rises:
  - 9 → 12 years: `+0.87` `[0.30, 1.57]`, driven by 2 of 35 postings stating 11–15 years that Haiku mislabeled in reach (vs 0 of 40 at 10 years).
  - 0 → 2 years: `+0.44` `[0.07, 0.82]` against a 34-posting reference containing new-grad postings outside the target floor that require a master's or PhD (a non-additive interaction confirmed by a one-hot fit).

## Infrastructure and Training Notes

- **`k8s/backlog` throughput on M3:** Three 2-thread pods answered 1.31 postings/s combined compared with ~1.2 postings/s for one pod, because the M3's 4P + 4E cores saturate early.
- **LoRA resume warmup (`finetune.train --resume`):** MLX Adam runs without bias correction and saves no optimizer state, so resuming 70 batches from batch 1,400 at full learning rate raised dev loss from `0.0150` to `0.0616`. Always apply a warmup on resume.
- **Rehearsed rollback:** `job-posting-classifier:pre-request-log` rollback and roll-forward each answered `/version` within ~5 seconds.
