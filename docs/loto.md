# W1: leave-one-task-out (LOTO) over the 7 seen tasks

**Status: implemented and tested on synthetic caches only. Nothing has run on CARC; no real numbers exist yet.**

Question: does reading (or fusing) an intermediate layer of the frozen OpenVLA-7B beat SAFE's final-layer feature
(L32) when the detector must generalize to a task it was not trained on? The seen_val depth sweep (R1) trains and
scores on the same 7 tasks. LOTO holds out one whole task at a time.

Code: `failure_prob/engine/loto.py` (protocol, metrics), `scripts/loto.py` (CLI), `scripts/carc/loto.slurm` and
`scripts/carc/submit_loto.sh` (CARC). Tests: `tests/test_loto.py`.

## Protocol

- **Tasks and folds.** The seen tasks are the tasks of the cache's `train` and `seen_val` splits: {1, 2, 4, 6, 7, 8, 9}
  (`protocol.UNSEEN_TASKS` = 0, 3, 5 are refused). Fold k trains on the other 6 tasks using **all** their `train` +
  `seen_val` episodes (~300) and scores the 50 episodes of task k. That gives 7 folds and one out-of-fold (OOF) score
  for each of the 350 seen episodes, per detector and seed. Seeds 0, 1 and 2 (`protocol.TRAIN_SEEDS`).
- **Splits read.** Only `train` and `seen_val`. The data goes through the depth sweep's `SeenOnlyCache` and its split
  guard, which raises before any `unseen_test` path is built. The loader's `allow_unseen` lock is never passed.
  LOTO has no way to read `unseen_test`.
- **Z-scoring (per fold).** For each layer and feature dimension, the mean and the population std are computed over
  **every step row (full length) of the fold's 6 training tasks** (their train and seen_val episodes). Features are
  then standardized as `(x - mean) / max(std, 1e-6)`.
  - This is the definition the cache's `norm_stats/` uses (`collection/build_cache.py`: float64 sums over step rows,
    `sqrt(E[x²] - mean²)`, stored as float32). It is the same one the depth sweep's `--normalize` and its avg path
    apply through the loader (`SharedCache.norm_stats`, floor 1e-6; see `docs/b5_standardization.md`). It is
    step-level, not episode-level.
  - The cache's `norm_stats/` is **never read**. Its statistics come from the train split, which includes the held-out
    task.
  - Fold statistics are sums of per-task sums over the 6 training tasks, never "all tasks minus the held-out one". The
    held-out task therefore cannot reach them, not even through rounding.
  - One small difference from the cache: `build_cache` summed the float32 features before they were stored as float16.
    LOTO sums the stored float16 values, because those are what it has.
- **Detectors.**
  - **L00–L33:** one cache layer, mean pooling, fold-z-scored. Probe: the locked B6 probe (`FrameworkMLPProbe` with
    `B6_SETTINGS`): MLP hidden 64, dropout 0.1, lr 3e-4, batch 8, at most 150 epochs, early stopping with patience 10
    on the loss of a 15% holdout. The settings are fixed and nothing is tuned.
  - **avg:** the depth sweep's all-layer average (`docs/orchestrator/09_S5_ALL_LAYER_AVERAGE.md`): the mean of the
    z-scored layers 1–31 and 33 (0 = embeddings and 32 = final post-norm are left out). Each layer is z-scored with the
    **fold** statistics. Same B6 probe.
  - **F3:** Dhyan's static-weight fusion with its reported configuration (`docs/results/fusion_F1_F2_F3_F6.md`,
    row 21): `static_weight_fusion`, `proj_dim` 64, layers L3 + L21 + L31, lr 3e-4, dropout 0.1, weight decay 0,
    the rest B6, B4 evaluator. It runs through `failure_prob.fusion_runner.run` with the fold's records:
    - `train` = the 6 training tasks, already z-scored with the fold statistics;
    - `seen_val` = the held-out task, cut at `min(length, task_min_step)` as the runner loads seen_val.

    No change to the fusion runner was needed. Afterwards the runner's checkpoint scores every step of the held-out
    rollouts, so F3's saved per-step scores also cover full rollouts. Their prefix up to the horizon must equal the
    runner's own scores; the run checks this. Its early-stopping holdout is drawn from the records it is given as
    `train` (`fusion_runner.holdout_split`), so it is the fold holdout. The runner also scores its `seen_val` (here: the
    held-out task) after every epoch, but only for its learning curve. Selection is by early stopping on the training
    holdout (`select_best_epoch` is off and is checked).
- **Early-stopping holdout.** B6's rule (`sweep_plugins._holdout_split`, `fusion_runner.holdout_split`): 15% of each
  (task, outcome) group of the **fold's training episodes**, drawn with the seed. It never contains the held-out task;
  the run checks this and records the ids in every row.
- **Training horizon.** Full rollouts, as in the depth sweep (R1) and the fusion runner's default.
- **Scoring: B4** (`failure_prob.engine.episode_metrics`). An episode's score is its max step score over
  `[0, min(length, task_min_step))`, with the horizon from `episodes.csv`, as in the depth sweep.
  - `task_min_step` is a property of the task, computed over all its episodes, the held-out ones included. That is
    SAFE's definition. It uses no labels beyond episode lengths.

## Metrics (aggregate)

Per detector, from the 350 OOF episode scores of each seed:

- **Pooled ROC-AUC** over the 350 concatenated OOF scores, per seed, then mean ± std over seeds. Also pooled PR-AUC
  (SAFE-style, `auc(recall, precision)`) and TPR at 5% FPR, all from B4's ranking code.
- **Per-task ROC-AUC:** 7 values, one per held-out task. Each is that fold's own AUC on its 50 episodes, mean ± std over
  seeds. The **task-mean ROC-AUC** is their mean (B4's `roc_auc_taskmean`).
- **95% CIs:** stratified bootstrap over episodes, 1000 resamples. The scheme follows the depth sweep: the same
  resampled episodes for every seed, the metric averaged over seeds, and the percentile interval of that average.
  - The strata are **task × outcome**, so every task keeps its count of failures and successes. That keeps each
    per-task AUC defined and the task mix of the pooled AUC fixed.
  - `--strata outcome` gives the depth sweep's outcome-only strata.
- **Paired bootstrap vs L32** (index 32, SAFE's feature) on the same episodes. Each detector and L32 are resampled with
  the same indices. The table reports, for pooled and for task-mean ROC-AUC:
  - the difference (detector − L32, both seed-means);
  - its 95% percentile CI;
  - a two-sided bootstrap p = 2 × min(share of resampled differences ≤ 0, share ≥ 0), capped at 1;
  - the share of resamples where the detector is not better.

> **Caveat (pooled OOF AUC):** the pooled OOF ROC-AUC concatenates scores from **7 differently trained models** (one
> per held-out task). Their score scales need not agree, so the pooled AUC also measures whether the models are
> calibrated alike across folds, not only how well they rank within a task. The task-mean ROC-AUC compares within a
> task only. Report both. The summary's `note` column repeats this.

## Commands

Local (synthetic or a local copy of the cache; the tests do the same):

```bash
python scripts/loto.py detectors                                   # array index -> detector (0-33, 34 avg, 35 F3)
python scripts/loto.py run --detector 32  --cache <cache>/v1 --out <loto_out>
python scripts/loto.py run --detector avg --cache <cache>/v1 --out <loto_out>
python scripts/loto.py run --detector F3  --cache <cache>/v1 --out <loto_out>
python scripts/loto.py aggregate --out <loto_out> --expect 0-33,avg,F3   # --bootstrap 1000 --reference L32 (defaults)
```

CARC: run these from the root of the checkout on a login node. They only submit; the jobs run on compute nodes.

```bash
export LOTO_PYTHON=<env>/bin/python          # torch, numpy, pandas, scikit-learn, scipy (+ omegaconf for F3)
export LOTO_CACHE_DIR=<cache>/v1
export LOTO_OUT=<results root>/loto/mean-trainnorm-b6-b4
scripts/carc/submit_loto.sh --account <account> --dry-run        # check the sbatch lines first
scripts/carc/submit_loto.sh --account <account>                   # layers %6, avg, F3, then the aggregate
sacct -j <job ids> --format=JobID,Elapsed,MaxRSS,State,ExitCode
```

Resubmitting the same command only computes the missing (detector, fold, seed) rows. Completed rows are reused and
each reuse is logged. A row that is unfinished or does not match is moved to `rows/_discarded/`, never deleted.
A single detector can be run with `--detectors 2,31-32` or `--detectors avg`. The aggregate job alone runs with
`sbatch --account=<account> --export=ALL,LOTO_MODE=aggregate --array=0 --mem=8G --time=01:00:00 scripts/carc/loto.slurm`.

### Slurm sizing

The sizing is extrapolated from the depth sweep's CARC measurements (4 CPUs). For the sweep, one normalized layer with
3 seeds and 210 training episodes took about 1 min (peak 3.1 GB); raw early layers took up to 3 min 49 s. LOTO trains
7 folds × 3 seeds on about 300 episodes, roughly 10× that.

| Detector | What dominates | Estimate | Request |
|---|---|---|---|
| L00–L33 (array `0-33%6`) | 21 trainings; float16 layer (~1.2 GB) + one fold's float32 records (~2.4 GB) | ~10 min typical, ~40 min worst case, ~5 GB | `--mem=10G --time=01:30:00` |
| avg (index 34) | reads 32 layers (~38 GB) once; one float32 average per fold (7 × ~2.4 GB) | ~20 GB | `--mem=32G --time=03:00:00` |
| F3 (index 35) | 3 layers + one fold's 3-layer records; the runner scores the held-out task every epoch | ~12 GB | `--mem=24G --time=08:00:00` |
| aggregate | 36 detectors × 3 seeds × 1000 resamples (~5 min measured locally) | < 2 GB | `--mem=8G --time=01:00:00` |

`loto.slurm` refuses to start avg or F3 with less memory than they need, so an unsized array task fails at once
instead of after hours. Check `sacct` after the first run and tighten the requests.

The job script follows `depth_sweep.slurm`:
- `PYTHONDONTWRITEBYTECODE=1`;
- logs go to the node's local disk and are copied into `logs/loto-<array job>_<task>.out` at the end (also on cancel
  or time-out);
- the interpreter comes from `LOTO_PYTHON` (no default path), the cache from `LOTO_CACHE_DIR`, the output from
  `LOTO_OUT`;
- there is no `--account` line; pass it at submit.

Exit codes: 2 bad configuration, 3 aggregate without matplotlib (tables still written), 4 aggregate with missing rows,
75 a read from the file system stalled (rerun the task).

## Outputs

```
<LOTO_OUT>/
  L00/ … L33/, avg/, F3/
    config.json                      detector, cache identity (manifest hash), folds with their test episode ids,
                                     probe / F3 settings, normalization and holdout definitions; reruns must match it
    rows/task{T}_seed{S}.json        one row per (held-out task, seed): train tasks, holdout ids, fold-stat digest,
                                     held-out AUC, fit info (epochs, best epoch), timing, peak RSS, commit, job ids,
                                     "completed": true
    rows/task{T}_seed{S}.scores.npz  the held-out task's OOF scores: per-step scores up to each episode's FULL length
                                     (flat float32 `step_scores` + `offsets`), `episode_scores` (B4), labels,
                                     `horizons` (min(length, task_min_step)), task and trajectory ids
    rows.csv                         the detector's rows (no job ids, no holdout id lists)
    fusion_runs/task{T}_seed{S}/     F3 only: the fusion runner's own output (config, metrics, learning curve,
                                     model.pt checkpoint, ~3 MB)
  oof_rows.csv                       every row of every detector
  oof_episode_scores.csv             detector, seed, trajectory_id, task_id, failure, OOF episode score (B4)
  summary.csv                        per detector: {roc_auc, pr_auc, tpr_at_5_fpr, roc_auc_taskmean} mean / std /
                                     per seed / 95% CI, roc_auc_task{T}, counts, bootstrap settings, the caveat note
  per_task.csv                       per detector and held-out task: ROC-AUC mean / std / per seed / 95% CI
  paired_vs_L32.csv                  per detector and metric (pooled, task-mean): delta, CI, p, share not better
  loto_depth_curve.png               pooled and task-mean OOF ROC-AUC per layer (seed band, CI bars; diamond = L33),
                                     avg and F3 as reference lines
```

**Per-step OOF scores for early-detection analyses.** Every `.scores.npz` holds the per-step scores of each held-out
episode up to its full length. Read it with `depth_sweep.load_eval_input` or plain `np.load`: episode `i` is
`step_scores[offsets[i]:offsets[i + 1]]`. For early detection at a fraction `q` of the B4 horizon, use
`max(step_scores_i[:ceil(q * horizons[i])])`. `max(step_scores_i[:horizons[i]])` equals `episode_scores[i]` (tested).

Rows made with settings other than the locked ones (only possible from Python, for tests) are marked TEMPORARY in
every file and in the plot title. The CLI has no way to change the probe or F3 settings.

## Caveats

- The pooled OOF AUC mixes 7 models (see above). Prefer the task-mean AUC for "does layer X generalize to a new task".
- There are only 7 folds with 50 episodes each. The per-task AUCs are noisy, and a task with few failures has a wide CI.
- The B6 settings and F3's hyper-parameters were chosen on the seen_val protocol, with the same 7 tasks. LOTO reuses
  them unchanged, so it is not fully nested; nothing is tuned on the held-out task.
- F3's early-stopping holdout is the fold holdout. Its per-epoch learning curve on the held-out task is computed by the
  runner but never used.
- This is still the seen-task pool (LIBERO-10 tasks 1, 2, 4, 6, 7, 8, 9). The unseen tasks (0, 3, 5) stay locked until
  the final benchmark.
