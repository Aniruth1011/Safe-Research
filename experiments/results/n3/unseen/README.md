# N3: final evaluation on unseen LIBERO-10 tasks (pre-registered)

**Split / protocol:** train on all 350 seen-task episodes (tasks 1, 2, 4, 6, 7, 8, 9; train + seen_val), test on
unseen_test (tasks 0, 3, 5; 150 episodes, 58 failures). One run, seeds 0–2, B4 episode scoring, settings fixed in
`docs/n3_preregistration.md` (signed 2026-11-30, SHA-256 `3d52812ab6f33c8b3d802fd1515414b223c7622b5fd01e29ce4ebbd5046fc6d1`,
commit 2f8b0eb). Not comparable with SAFE's published Table 1 (single split, not SAFE's 3-split protocol).

**Provenance (every row of every file):** code commit 4619f8b (clean tree), config digest 80fd66e4721dce0f, pre-reg
SHA-256 3d52812a…, cache manifest SHA-256 4a671447…, test `unseen`, `allow_unseen` true. 6 job groups (eml, safe,
layers, avg, F3, aggregate), one attempt each, no resubmits (`attempts.jsonl`). EM+L pair selected by inner LOTO on the
350 seen episodes: early-middle L12 + late L31.

**Disclosure (pre-reg section 8):** results for the four finalists and L32 were read before the SAFE and EM+L jobs
finished (deviation from pre-reg section 7, decided by the lead); no job was changed as a result, and all reported
numbers come from the final aggregate step. The early read (`early_read/`, script `scripts/n3_early_read.py`) is
identical to the aggregate (max abs difference 0).

## Detectors (ROC-AUC etc. in %, mean over seeds; 95% bootstrap CIs, 10,000 resamples stratified by task × outcome)

| Detector | Pooled ROC-AUC | Task-mean ROC-AUC | PR-AUC | TPR@5%FPR | Task 0 | Task 3 | Task 5 |
|---|---|---|---|---|---|---|---|
| A1 L32-B6 (comparator) | 63.2 [54.4, 71.6] | 61.0 [52.5, 69.3] | 57.6 [47.8, 67.4] | 25.3 [10.9, 35.6] | 69.3 [52.9, 84.0] | 62.4 [48.4, 75.1] | 51.4 [36.7, 66.5] |
| F-L L31 | 66.2 [58.2, 73.9] | 63.1 [54.9, 71.0] | 59.8 [50.9, 68.7] | 22.4 [12.6, 33.3] | 72.5 [57.1, 85.5] | 66.8 [54.0, 78.6] | 50.1 [35.6, 64.8] |
| F-M L12 | 60.2 [52.6, 67.3] | 54.7 [46.6, 62.6] | 52.4 [44.2, 60.7] | 14.4 [6.9, 23.0] | 73.1 [59.6, 84.8] | 50.6 [34.9, 65.8] | 40.5 [26.7, 54.4] |
| F-A all-layer avg | 65.3 [58.5, 71.5] | 55.0 [46.6, 63.1] | 59.3 [51.0, 67.4] | 19.5 [9.2, 33.3] | 72.3 [56.1, 86.6] | 61.6 [46.4, 75.7] | 31.2 [18.5, 44.7] |
| F-3 F3 (L3+L21+L31) | 68.2 [60.5, 75.3] | 62.8 [54.2, 70.8] | 62.1 [52.8, 71.0] | 27.0 [9.2, 38.5] | 74.4 [58.7, 87.7] | 65.9 [51.6, 78.9] | 48.0 [33.4, 63.0] |
| EMLF3 (L12+L31) | 65.7 [57.9, 72.9] | 60.7 [52.2, 68.9] | 59.9 [51.0, 68.5] | 22.4 [13.2, 35.6] | 76.3 [62.7, 87.8] | 63.5 [49.4, 76.4] | 42.3 [26.6, 59.0] |
| EMLscore (L12+L31) | 65.6 [57.8, 72.8] | 60.0 [51.5, 68.1] | 57.9 [48.9, 66.9] | 23.6 [10.9, 33.3] | 72.2 [57.2, 85.2] | 60.1 [45.8, 73.4] | 47.6 [32.2, 63.1] |
| D1 SAFE MLP raw | 73.1 [67.0, 79.2] | 70.1 [60.5, 79.3] | 70.3 [63.5, 76.6] | 34.5 [23.0, 45.4] | 74.8 [58.4, 89.0] | 76.0 [62.4, 87.7] | 59.5 [38.3, 79.2] |
| D2 SAFE MLP norm (descriptive) | 74.7 [68.0, 80.9] | 71.1 [60.9, 80.6] | 69.9 [62.5, 76.9] | 32.8 [17.2, 47.1] | 73.1 [54.1, 89.9] | 74.1 [60.1, 86.1] | 66.0 [45.5, 84.4] |
| D4 SAFE cosine k-NN (descriptive) | 61.3 [54.0, 68.8] | 58.5 [47.9, 68.6] | 58.4 [48.9, 67.6] | 15.5 [8.6, 37.9] | 47.7 [28.5, 66.8] | 67.0 [51.0, 81.6] | 60.7 [40.7, 79.2] |

Per-task n (failures): task 0 50 (18), task 3 50 (27), task 5 50 (13). Per-task CIs: bootstrap over that task's
episodes stratified by outcome. Seed std and per-seed values in `stats/summary.csv`.

## Co-primary tests (vs A1; two-sided, α = 0.025 each, 97.5% CIs)

| Test | Comparison | Metric | Δ (pp) | 97.5% CI | p | Significant |
|---|---|---|---|---|---|---|
| 1 | L31 vs L32-B6 | pooled ROC-AUC | +3.0 | [−1.2, +7.6] | 0.112 | no |
| 2 | L12 vs L32-B6 | task-mean ROC-AUC | −6.3 | [−16.4, +3.9] | 0.170 | no |

## Secondary tests (one Holm family of 9, α = 0.05, 95% CIs)

| Comparison | Metric | Δ (pp) | 95% CI | p (raw) | p (Holm) | Reject |
|---|---|---|---|---|---|---|
| L12 vs L32-B6 | pooled | −3.1 | [−11.5, +5.5] | 0.4872 | 1.0000 | no |
| avg vs L32-B6 | pooled | +2.0 | [−4.2, +8.6] | 0.5358 | 1.0000 | no |
| F3 vs L32-B6 | pooled | +5.0 | [−0.4, +10.8] | 0.0752 | 0.5264 | no |
| L31 vs F3 | pooled | −2.0 | [−7.3, +3.1] | 0.4674 | 1.0000 | no |
| L31 vs SAFE MLP raw | pooled | −6.9 | [−14.0, −0.1] | 0.0480 | 0.3840 | no |
| L32-B6 vs SAFE MLP raw | pooled | −9.9 | [−17.3, −2.7] | 0.0056 | 0.0504 | no |
| EMLF3 vs L32-B6 | task-mean | −0.3 | [−7.1, +6.4] | 0.9334 | 1.0000 | no |
| EMLscore vs L32-B6 | task-mean | −1.1 | [−7.4, +5.3] | 0.7346 | 1.0000 | no |
| EMLscore vs L32-B6 | pooled | +2.4 | [−3.3, +8.3] | 0.4152 | 1.0000 | no |

## Files
- `stats/summary.csv`, `per_task.csv`, `primary.csv`, `secondary.csv`, `statistics.json`: the aggregate step's output.
- `stats/episode_scores.csv`: B4 episode score per detector, seed and unseen episode.
- `run_config.json`, `attempts.jsonl`, `COMPLETE`: run configuration, attempt log and completion marker (file hashes).
- `early_read/`: the early read (A1, F-L, F-M, F-A, F-3 and both co-primary tests).
