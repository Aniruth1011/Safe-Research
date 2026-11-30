# Depth sweep results (R1, R3, R4)

Single-layer probes on every residual-stream layer of frozen OpenVLA-7B, on our
fixed split. These are the source files for the depth-sweep numbers quoted in
`docs/` and in the fusion and layer-selection write-ups. Produced by
`scripts/depth_sweep.py` (run + aggregate) via `scripts/carc/submit_depth_sweep.sh`.

| Folder | Row | Pooling over steps | Features | Layers |
|---|---|---|---|---|
| `mean-trainnorm-train_full-framework_mlp_b6-b4/` | R1 | mean | z-scored with train-split statistics | 0–33 + avg |
| `mean-raw-train_full-framework_mlp_b6-b4/` | R4 | mean | raw (no normalization) | 0–33 + avg |
| `first-trainnorm-train_full-framework_mlp_b6-b4/` | R3 | first token | train-normalized | 27, 29–32 |
| `last-trainnorm-train_full-framework_mlp_b6-b4/` | R3 | last token | train-normalized | 27, 29–32 |

Each folder has `summary.csv` (one row per layer, seed means, std and CIs),
`per_task.csv` (per layer and per seen_val task), `results.csv` (one row per
layer and seed), `config.json` (run settings) and `depth_curve.png`.
The per-row `rows/*.json` files were not copied: they repeat `results.csv`
row for row and only add cluster log paths and Slurm job IDs.

## Protocol

- Train on `train` (210 episodes, full horizon); evaluate on **seen_val**
  (140 episodes, 71 failures). unseen_test is not used.
- Probe: B6 `framework_mlp` (hidden 64, dropout 0.1, lr 3e-4, batch 8, up to
  150 epochs, early stopping on a 15% train holdout, patience 10).
- Scorer: B4 `episode_max_at_task_min_step_v1` (episode score = max step score
  up to the task's minimum step count).
- 3 seeds (0, 1, 2); metrics are seed means. 95% CIs from 1000 bootstrap
  resamples over seen_val episodes.
- Cache v1 (manifest sha256 `4a671447…122e`).
- Code commit: R1 and R4 at `31b9ffc`, R3 at `443e49a` (from `git_commit` in
  `results.csv`; both are on main).

Layer index: 0 = token embeddings, 1–31 = transformer blocks 1–31, 32 = block
32 output after the final RMSNorm (SAFE's feature), 33 = block 32 output before
the norm, avg (layer `-1` in the CSVs) = S5 all-layer average, the mean of
z-scored layers 1–31 and 33. The avg row is z-scored in both R1 and R4, so it
is identical in the two runs.

## Headline numbers (seen_val ROC-AUC ×100, from `summary.csv`)

Pooled = `val_roc_auc_mean` [95% CI]; per-task = `val_roc_auc_taskmean_mean`
(mean over the 7 seen_val tasks).

| Layer | R1 pooled | R1 per-task | R4 pooled | R4 per-task |
|---|---|---|---|---|
| L29 | 75.6 [68.1, 82.6] | **70.5** | 73.9 [66.3, 81.1] | 64.1 |
| L31 | **77.1** [69.9, 83.7] | 68.4 | **77.8** [70.3, 84.2] | **70.5** |
| L32 (SAFE) | 75.4 [67.9, 82.6] | 67.4 | 75.8 [68.0, 83.0] | 68.2 |
| avg | 73.7 [65.4, 81.2] | 69.8 | 73.7 [65.4, 81.2] | 69.8 |

Bold = best layer in that column over all 35 rows. R3 (first / last token
pooling) is below mean pooling at every layer tried; best pooled is 71.6 (first,
L27) and 72.5 (last, L27). All late-layer differences are inside the CIs.

S1–S3 output of `scripts/select_layers.py` on these runs will be added later.
