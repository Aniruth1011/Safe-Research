# N3 pre-registration: final evaluation on unseen LIBERO-10 tasks

**Status: SIGNED OFF 2026-11-30** (Akash as lead; team agreed), before any unseen access. Finalists were chosen
from the leave-one-task-out (LOTO) results on seen tasks (section 4) and agreed with Aniruth. This file is now
frozen: changes need a dated entry under "Amendments", made before the unlock.

## 1. Question
On LIBERO-10 tasks never seen in training, does a failure detector that reads (or fuses) intermediate layers of
frozen OpenVLA-7B beat one that reads the final layer (SAFE's feature, L32)?

## 2. Data
- Cache v1, mean pooling over tokens, 34 layers (index 0 = embeddings, 1–31 = blocks, 32 = final after RMSNorm
  = SAFE's feature, 33 = block 32 before norm), `avg` = S5 all-layer average (mean of z-scored layers 1–31 + 33).
- **Training data: train + seen_val = all 350 seen-task episodes** (tasks 1, 2, 4, 6, 7, 8, 9).
  *Change from the progress-report protocol*, which trained on train (210) only and used seen_val for selection.
  Model selection is now done on LOTO (W1), so seen_val is free to train on.
- **Test data: unseen_test, 150 episodes, tasks 0, 3, 5.** Read by the N3 runner only, after the unlock: only the
  scoring jobs read unseen_test, each needed layer at most once per job, all in one submission; no unseen results
  are looked at before all jobs finish.
- Normalization: per-feature z-score with mean/std computed from the 350 training episodes (same definition as
  the B5 train statistics and the LOTO fold statistics), recomputed for N3. The cache's `norm_stats/` are not used.
- Horizon / scoring (B4): episode score = max per-step score over steps `[0, min(length, task_min_step))`,
  `task_min_step` from `episodes.csv` (SAFE's per-task minimum rollout length; for unseen tasks it is the minimum
  over that task's rollouts, as in SAFE; it does not use labels).

## 3. Detectors (all run, all reported)
One N3 run, with our runner (LOTO runner extended to N3 + a thin adapter for the SAFE baselines), training every
detector on the 350 seen episodes. Fixed settings, no tuning on unseen data. Seeds 0, 1, 2 for every detector.

| ID | Detector | Settings | Role |
|---|---|---|---|
| A1 | **L32-B6**: B6 probe on L32 (SAFE's layer, our probe), normalized | B6 | comparator for all tests |
| F-L | **L31**, B6 probe, normalized | B6, layer 31 | finalist, co-primary test 1 |
| F-M | **L12**, B6 probe, normalized | B6, layer 12 | finalist, co-primary test 2 |
| F-A | All-layer average `avg`, B6 probe, normalized | B6 | finalist (secondary) |
| F-3 | F3 static-weight fusion (Dhyan), L3+L21+L31, normalized | F3 config from `docs/results/fusion_F1_F2_F3_F6.md` (proj 64, lr 3e-4, dropout 0.1, wd 0, rest B6) | finalist (secondary) |
| F-EM | EM+L: nested early-middle (1–20) + late (27–33) pair, via F3 (EMLF3) and via score combo (EMLscore) | layers chosen by inner LOTO on the 350 seen episodes, then frozen | included if its LOTO run completes + is committed (section 4); secondary: both task-mean, EMLscore also pooled |
| D1 | SAFE MLP raw (C1, SAFE IndepModel) on L32 | C1 winner: lr 3e-4, λ 1.0, batch 64, 1000 epochs, final epoch | baseline; in two secondary tests (section 6) |
| D2 | SAFE MLP normalized on L32 | C1-norm winner: lr 1e-4, λ 1e-2, otherwise as D1 | descriptive, no tests |
| D4 | SAFE cosine k-NN (C3, SAFE EmbedModel) on L32 | C3 winner: cosine, top-k 10, cumsum, all training episodes (deterministic; seeds identical) | descriptive, no tests |

B6 = framework `single_layer_mlp`, hidden 64, dropout 0.1, lr 3e-4, batch 8, ≤150 epochs, early stopping on
loss (patience 10) on a 15% holdout of the 350 training episodes, stratified by task and outcome, chosen with
the seed. Never on unseen data. The SAFE baselines run a fixed 1000 epochs and use the final epoch (no checkpoint
selection, so B2 is not needed).

**Excluded:** D3 SAFE LSTM (C2) — dropped before sign-off for compute time (~20 h), descriptive only (it was never
part of any test); its seen_val result stays in `experiments/manifests/C2_safe_lstm.yaml`. F4 (gated) and F5
(residual) fusion — not in the agreed finalist list (2026-11-29). Aniruth's
evaluation suite (branch `row36-37-evaluation`: raw features, SAFE training settings, train-only, seen_val grid
selection) is a separate protocol. Any of its numbers reported elsewhere are labelled as that protocol and are
never presented as superseding or comparable to the results here.

## 4. Finalist selection (from W1 LOTO only)
- F-L = the layer with the highest LOTO pooled out-of-fold ROC-AUC (mean over seeds 0–2) among layers 0–33,
  with the B6 probe. Ties (within 0.1 pp) go to the later layer.
- Applied 2026-11-29 (LOTO results `experiments/results/loto/mean-trainnorm-b6-b4/summary.csv`, branch
  akash/loto 3fde14b): L12 pooled 69.86, L31 69.77 (Δ 0.09 pp < 0.1 pp → tie → later layer) ⇒ **F-L = L31**.
  L12 is added as finalist F-M (best LOTO task-mean ROC-AUC 67.3 vs L32 59.9, L31 62.1).
- F-A, F-3 are included regardless of their LOTO rank (planned contrasts).
- F-EM inclusion rule (fixed 2026-11-29, before the EM+L LOTO results were reported): EMLF3 and EMLscore are
  both included **regardless of their LOTO results**, as a planned contrast for the early+late hypothesis,
  provided the EM+L LOTO run completes and its results are committed (branch akash/loto-emL) and cited here
  before sign-off. If the run does not complete or is not committed by sign-off, both are dropped.
- EM+L LOTO run completed 2026-11-30 and committed: `experiments/results/loto/emL-b6-b4/` (branch akash/loto-emL
  f3ca563; per-fold picks in `selection/selection.csv`). Condition met ⇒ EMLF3 and EMLscore included.
- Machine-readable status, set at sign-off and read by the N3 runner (INCLUDED or DROPPED):
  `EM+L status: INCLUDED`
- Finalist list agreed with Aniruth 2026-11-29: L31, L12, avg, F3 (+ EM+L per the rule above); SAFE MLP/k-NN
  baselines (SAFE MLP raw also in two secondary tests; SAFE LSTM dropped for compute time).

## 5. Primary comparisons (two co-primary tests)
Both against A1 (L32-B6): same probe, same training data, same seeds, so each isolates the layer choice.
- **Test 1: F-L (L31) vs A1 on pooled unseen ROC-AUC** (150 episodes).
- **Test 2: F-M (L12) vs A1 on task-mean unseen ROC-AUC** (mean of the per-task ROC-AUCs on tasks 0, 3, 5).

Each test is two-sided at α = 0.025 (Bonferroni over the two, family-wise α = 0.05), paired stratified bootstrap
(section 6). Reported for each: Δ = AUC(detector) − AUC(A1) in percentage points, its **97.5%** bootstrap CI, and
the p-value. A test is significant iff p < 0.025 (equivalently, the 97.5% CI excludes 0).

**Power note (test 2):** the task-mean averages only 3 per-task ROC-AUCs, each over ~50 episodes with an uneven
outcome split, so its CI will be wide (on LOTO with 7 tasks × 50 episodes, task-mean CIs were already about
±5–6 pp). Test 2 has low power: a non-significant result is weak evidence of no effect, and the per-task
estimates should be read with their CIs.

## 6. Metrics and tests
- Per detector, per seed: pooled ROC-AUC over the 150 unseen episodes, per-task ROC-AUC (tasks 0, 3, 5) and their
  mean, PR-AUC (failure = positive), TPR at 5% FPR. Reported as mean ± std over seeds.
- CIs: stratified (by task × outcome) bootstrap over episodes, 10,000 resamples, the metric averaged over the
  3 seeds inside each resample; percentile intervals. Paired comparisons use the same resamples for both
  detectors; two-sided p-value from the bootstrap distribution of the difference.
- Secondary comparisons (one Holm family, two-sided, α = 0.05, each with Δ and 95% CI):
  - on pooled unseen ROC-AUC: F-M vs A1; F-A vs A1; F-3 vs A1; F-L vs F-3; F-L vs D1 (L31-B6 vs SAFE MLP raw);
    A1 vs D1 (probe effect at the same layer, L32-B6 vs SAFE MLP raw);
  - on task-mean unseen ROC-AUC: EMLF3 vs A1 and EMLscore vs A1 (F-EM, see section 4), because EM+L may use
    different layers per LOTO fold, which makes its pooled LOTO AUC a mix of differently-built models;
  - on pooled unseen ROC-AUC: EMLscore vs A1 (added 2026-11-30, after the EM+L LOTO results and before any unseen
    access). Rationale: EMLscore was chosen from LOTO; in N3, EM+L is a single model (one em*/late* pair selected
    by inner LOTO over the 7 seen tasks) trained on all 350 episodes, so the pooled-mixing concern above does not
    apply to the unseen evaluation. The task-mean test is kept.
  The Holm family therefore has 9 tests.
  Everything else is descriptive.
- Per-task ROC-AUC for every detector in section 3 (comparator, finalists, D1, D2, D4) on each of tasks 0, 3, 5, with
  95% CIs from a bootstrap over that task's episodes stratified by outcome (10,000 resamples, seed-averaged as
  above). Descriptive only, no tests.
- D1, D2 and D4 get the same metrics and CIs as everything else; D2 and D4 are not part of any test, D1 only in
  the two secondary tests above.
- Not comparable with SAFE's published Table 1 (single split, not SAFE's 3-split protocol). The 3-split
  comparison is W6, after N3, labelled post-hoc.

## 7. Run rules
- Runner built with tests and dry-run with a held-out seen task standing in for unseen, before unlock.
- unseen_test is read only behind the runner's explicit `allow_unseen` flag, in Akash's account, after Akash
  unlocks it on CARC; the runner is submitted once; Akash relocks after it finishes.
- Every detector in section 3 runs in that one submission. Only the scoring jobs read unseen_test, each needed
  layer at most once per job; no unseen results are looked at before all jobs finish. Raw per-step and per-episode
  unseen scores are saved.
- No reruns, no new variants, no changed settings after unlock. A crashed job may be resubmitted unchanged
  (same commit, same config), logged with the reason. The run's completion marker is written only after all
  scoring has finished, so a crash does not block the unchanged resubmit.
- All results are reported, including detectors that lose.

## 8. Amendments
- **2026-11-30 18:52Z, after the unlock (deviation from section 7), decided by Akash.** Once the layers, avg and F3
  jobs finished, and while the EM+L and SAFE jobs were still running, unseen results were read early for the sheet:
  pooled and task-mean unseen ROC-AUC with CIs for L31, L12, avg, F3 and L32, plus the two co-primary tests, computed
  from the saved scores with the runner's own statistics code. Conditions: no job cancelled, changed or resubmitted
  because of what was seen (unchanged crash resubmits only, as section 7 allows); the EM+L and SAFE jobs run to
  completion; the reported numbers come from the aggregate step, and if they differ from the early read the
  aggregate wins and the difference is noted. The signed version (SHA-256 3d52812a…fc6d1, akash/n3-runner 2f8b0eb)
  governs the run; this amendment is committed after the run completes so the run's hash check is unchanged.

## 9. Sign-off checklist (all met 2026-11-30)
1. EM+L: LOTO results committed and cited (section 4) — done.
2. N3 runner built, tested and dry-run on held-out seen task 4 (train on the other 6 seen tasks): every detector
   and seed reproduced the LOTO / EM+L task-4 scores exactly (max abs per-step and per-episode difference 0.0);
   SAFE baselines D1, D2, D4 ran end to end — done.
3. Team sign-off: Akash signed off as lead on 2026-11-30, team agreed — done. Unlock follows.
(Decided 2026-11-26: comparator L32-B6, two-sided, CI of the difference. 2026-11-29: two co-primary tests at
α = 0.025 each with 97.5% CIs; F-S dropped; finalists agreed with Aniruth; F4/F5 excluded; SAFE baselines D2–D4
descriptive (D3 later dropped for compute time); one N3 run with our runner. Later 2026-11-29: D1 (SAFE MLP raw) moved into Holm via F-L vs D1
and A1 vs D1;
EM+L included regardless of LOTO results if completed and committed before sign-off.)
