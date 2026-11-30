"""Leave-one-task-out (LOTO) cross-validation on the 7 SEEN LIBERO-10 tasks.

    fold k: train on the other 6 seen tasks (ALL their train + seen_val episodes)  ->  score the held-out task

Every seen episode is scored exactly once per seed (out of fold, OOF). Detectors:
    L00 .. L33   one cache layer, the locked B6 probe (sweep_plugins.FrameworkMLPProbe, B6_SETTINGS), fixed
    avg          the depth sweep's all-layer average pseudo-layer: mean of the z-scored layers 1-31 and 33
    F3           Dhyan's static-weight fusion (static_weight_fusion, proj_dim 64, L3 + L21 + L31) through
                 failure_prob.fusion_runner, with its F3 settings from docs/results/fusion_F1_F2_F3_F6.md

Protocol (tests/test_loto.py checks each point):
  * z-scoring: per fold, per layer and feature dimension, mean and std over every step row (full length) of the
    fold's TRAINING episodes only, the same definition as the cache's norm_stats (collection/build_cache.py: float64
    sums, population std, stored as float32) applied as (x - mean) / max(std, 1e-6) (collection/load_cache.py).
    The cache's norm_stats/ folder is never read: it was fit on the train split, which includes the held-out task.
    Fold statistics are sums of per-task sums over the 6 training tasks only (never "total minus held-out"), so the
    held-out task cannot reach them, not even through rounding.
  * early stopping: the B6 holdout (15% of the fold's training episodes, stratified by task and outcome, drawn
    with the seed; sweep_plugins._holdout_split / fusion_runner.holdout_split). It never contains the held-out task.
  * scoring: B4 (failure_prob.engine.episode_metrics): episode score = max step score over
    [0, min(length, task_min_step)), as in the depth sweep.
  * only the train and seen_val splits are read (depth_sweep.SeenOnlyCache and its split guard); unseen_test never.

Outputs, under <out>/<detector>/ (run) and <out>/ (aggregate):
    <detector>/config.json                     the detector's configuration; a rerun into the folder must match it
    <detector>/rows/task{T}_seed{S}.json       one row per (held-out task, seed), written atomically, "completed"
    <detector>/rows/task{T}_seed{S}.scores.npz the held-out task's per-step scores, labels, horizons, ids (OOF)
    <detector>/rows.csv                        all rows of the detector (no job fields)
    <detector>/fusion_runs/task{T}_seed{S}/    F3 only: fusion_runner's own output for that fold and seed
    oof_rows.csv, oof_episode_scores.csv, summary.csv, per_task.csv, paired_vs_L32.csv, loto_depth_curve.png
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from failure_prob.engine import depth_sweep as ds
from failure_prob.engine.episode_metrics import _ranking_metrics, episode_scores
from failure_prob.engine.sweep_plugins import B6_SETTINGS, EvalInput, _holdout_split, make_framework_mlp
from failure_prob.protocol import TRAIN_SEEDS, UNSEEN_TASKS

EXPERIMENT = "W1_loto_seen_tasks"
STD_FLOOR = 1e-6                     # collection/load_cache.py SharedCache.norm_stats
AVG = "avg"
F3 = "F3"
EMLF3, EMLSCORE = "EMLF3", "EMLscore"  # EM+L second pass (failure_prob/engine/loto_emL.py); aggregated like the rest
REFERENCE = "L32"                    # SAFE's feature (final layer after the norm)
TRAIN_HORIZON = "full"               # as the depth sweep (R1) and the fusion runner's default
METRICS = ("roc_auc", "pr_auc", "tpr_at_5_fpr", "roc_auc_taskmean")
PAIRED_METRICS = ("roc_auc", "roc_auc_taskmean")

# F3 as reported in docs/results/fusion_F1_F2_F3_F6.md (row 21): static learned weights with a 64-d projection on
# L3 + L21 + L31, the searched winner lr 3e-4 / dropout 0.1 / weight decay 0 (= the B6 values), the rest B6.
F3_SETTINGS = {"model": "static_weight_fusion", "layers": [3, 21, 31], "proj_dim": 64, "head": "mlp",
               "hidden_dim": 64, "dropout": 0.1, "lr": 3e-4, "weight_decay": 0.0, "epochs": 150, "batch_size": 8,
               "early_stopping_patience": 10, "es_holdout_fraction": 0.15, "es_min_delta": 0.0, "grad_clip": 0.0,
               "learn_weights": True, "init_weights": None, "aggregation": "max",
               "evaluator": "failure_prob.engine.episode_metrics:make_evaluator",
               "horizon": "task_min_step", "train_horizon": "full", "normalize": True}


# ----------------------------------------------------------------------------------------------- detectors
def detector_names(n_layers: int = 34) -> list[str]:
    """Array order of the Slurm job: L00..L33, avg, F3."""
    return [f"L{l:02d}" for l in range(n_layers)] + [AVG, F3]


def parse_detector(token) -> str:
    """'7', 'L7', 'L07' -> 'L07'; 'avg' -> 'avg'; 'F3'/'f3' -> 'F3'; 'EMLF3' / 'EMLscore' (any case) as named."""
    t = str(token).strip()
    if t.lower() == AVG:
        return AVG
    for name in (EMLF3, EMLSCORE):
        if t.lower() == name.lower():
            return name
    if t.upper() == F3:
        return F3
    digits = t[1:] if t[:1] in ("L", "l") else t
    if not digits.isdigit():
        raise ValueError(f"unknown detector {token!r}: use a layer index (7 or L07), 'avg' or 'F3'")
    return f"L{int(digits):02d}"


def parse_detectors(spec: str, n_layers: int = 34) -> list[str]:
    """'0-33,avg,F3' -> ['L00', ..., 'L33', 'avg', 'F3']."""
    out: list[str] = []
    for part in filter(None, (p.strip() for p in str(spec).split(","))):
        lo, sep, hi = part.partition("-")
        if sep and lo.isdigit() and hi.isdigit():
            out += [f"L{l:02d}" for l in range(int(lo), int(hi) + 1)]
        else:
            out.append(parse_detector(part))
    return list(dict.fromkeys(out))


def detector_for_index(index: int, n_layers: int = 34) -> str:
    names = detector_names(n_layers)
    if not 0 <= int(index) < len(names):
        raise ValueError(f"array index {index} outside 0..{len(names) - 1} ({names[0]}..{names[-1]})")
    return names[int(index)]


def layer_of(detector: str) -> int | None:
    return int(detector[1:]) if detector.startswith("L") else None


# ----------------------------------------------------------------------------------------------- data
class LotoData:
    """The seen episodes of the cache (train + seen_val of the 7 seen tasks) and their raw feature files.

    Built on depth_sweep.SeenOnlyCache: it refuses unseen_test before any file is opened and refuses a cache whose
    train/seen_val holds an unseen task. Feature files are read whole and sequentially (read_npy_sequential)."""

    def __init__(self, cache_dir, loader: Path = ds.DEFAULT_LOADER, pool: str = "mean", log=print, on_progress=None):
        self.seen = ds.SeenOnlyCache(Path(cache_dir), loader, log=log, on_progress=on_progress)
        self.root, self.pool, self._log, self._on_progress = Path(cache_dir), pool, log, on_progress
        pools = self.seen.manifest.get("pools_exported")
        if pools is not None and pool not in pools:
            raise ValueError(f"pool {pool!r} not in this cache (pools_exported: {list(pools)})")
        eps = self.seen.episodes
        self.episodes = eps[eps.split.isin(ds.ALLOWED_SPLITS)].reset_index(drop=True)
        self.tasks = sorted(int(t) for t in self.episodes.task_id.unique())
        if set(self.tasks) & set(UNSEEN_TASKS):     # SeenOnlyCache already refuses this; kept as a second guard
            raise ValueError("seen episodes include an unseen task")
        if len(self.tasks) < 2:
            raise ValueError(f"LOTO needs at least 2 seen tasks, found {self.tasks}")
        self.names = self.seen.layer_names()

    def read(self, layer: int, split: str) -> np.ndarray:
        ds._check_split(split)                          # unseen_test: PermissionError before any path is built
        if not 0 <= int(layer) < len(self.names):
            raise ValueError(f"layer {layer} not in this cache (0..{len(self.names) - 1})")
        path = self.root / "features" / self.pool / split / f"L{int(layer):02d}.npy"
        return ds.read_npy_sequential(path, log=self._log, on_progress=self._on_progress)

    def read_layer(self, layer: int) -> dict[str, np.ndarray]:
        """{split: float16 [rows, D]} for train and seen_val."""
        return {split: self.read(layer, split) for split in ds.ALLOWED_SPLITS}

    def identity(self) -> dict:
        return self.seen.identity()


@dataclass(frozen=True)
class Fold:
    held_out: int
    train_tasks: tuple[int, ...]


def make_folds(tasks) -> list[Fold]:
    tasks = sorted(int(t) for t in tasks)
    return [Fold(t, tuple(u for u in tasks if u != t)) for t in tasks]


def task_sums(episodes, arrays: dict[str, np.ndarray]) -> dict[int, tuple[np.ndarray, np.ndarray, int]]:
    """Per seen task: (sum, sum of squares, rows) over every step row of its episodes, in float64 (as build_cache)."""
    out: dict[int, list] = {}
    for ep in episodes.itertuples():
        x = arrays[ep.split][ep.row_start:ep.row_end].astype(np.float64)
        acc = out.setdefault(int(ep.task_id), [np.zeros(x.shape[1]), np.zeros(x.shape[1]), 0])
        acc[0] += x.sum(0)
        acc[1] += (x ** 2).sum(0)
        acc[2] += x.shape[0]
    return {t: (s, q, n) for t, (s, q, n) in out.items()}


def fold_stats(sums: dict, train_tasks) -> tuple[np.ndarray, np.ndarray, int]:
    """(mean, std, rows) over the training tasks only: build_cache's norm_stats definition (float64 sums, population
    std, stored float32). The std is NOT floored here; zscore() applies the loader's 1e-6 floor."""
    train_tasks = sorted(int(t) for t in train_tasks)
    s = sum(sums[t][0] for t in train_tasks)
    q = sum(sums[t][1] for t in train_tasks)
    n = sum(sums[t][2] for t in train_tasks)
    mean = s / n
    std = np.sqrt(np.maximum(q / n - mean ** 2, 0.0))
    return mean.astype(np.float32), std.astype(np.float32), int(n)


def zscore(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (x.astype(np.float32) - mean) / np.maximum(std, STD_FLOOR)


def stats_digest(stats) -> str:
    h = hashlib.sha256()
    for mean, std, n in stats:
        h.update(np.ascontiguousarray(mean, np.float32).tobytes())
        h.update(np.ascontiguousarray(std, np.float32).tobytes())
        h.update(str(int(n)).encode())
    return h.hexdigest()[:16]


def horizon_of(ep) -> int:
    return int(min(int(ep.length), int(ep.task_min_step)))


def _record(features, ep):
    """FeatureStore-style record (as load_cache.SharedCache.records) plus task_min_steps (as SeenOnlyCache).
    features: a [1, T, K, D] float32 tensor."""
    import torch
    t = features.shape[1]
    return {"features": features, "mask": torch.ones(1, t, dtype=torch.bool),
            "labels": torch.tensor([float(ep.failure)]), "task_ids": [int(ep.task_id)],
            "trajectory_ids": [ep.trajectory_id], "task_min_steps": [int(ep.task_min_step)]}


def _stop(ep, horizon: str) -> int:
    return int(ep.row_end) if horizon == "full" else int(ep.row_start) + horizon_of(ep)


class LayerSource:
    """Raw float16 features of one or more layers (both seen splits), and per-task sums for the fold statistics.
    `arrays` / `sums` (one per layer, as read_layer / task_sums return them) reuse layers that are already in memory."""

    def __init__(self, data: LotoData, layers: list[int], arrays: list | None = None, sums: list | None = None):
        self.data, self.layers = data, [int(l) for l in layers]
        self.arrays = list(arrays) if arrays is not None else [data.read_layer(l) for l in self.layers]
        self.sums = list(sums) if sums is not None else [task_sums(data.episodes, a) for a in self.arrays]
        if len(self.arrays) != len(self.layers) or len(self.sums) != len(self.layers):
            raise ValueError("LayerSource: one array and one sums table per layer")

    def stats(self, fold: Fold) -> list[tuple[np.ndarray, np.ndarray, int]]:
        return [fold_stats(s, fold.train_tasks) for s in self.sums]

    def fold_records(self, fold: Fold, test_horizon: str = "full") -> tuple[list, list, list]:
        """(train records at the full horizon, held-out task records at test_horizon, per-layer fold stats).
        Features [1, T, K, D] float32, z-scored with the fold statistics of each layer."""
        import torch
        stats = self.stats(fold)
        train, test = [], []
        for ep in self.data.episodes.itertuples():
            is_test = int(ep.task_id) == fold.held_out
            stop = _stop(ep, test_horizon if is_test else TRAIN_HORIZON)
            x = np.stack([zscore(a[ep.split][ep.row_start:stop], m, s) for a, (m, s, _) in zip(self.arrays, stats)],
                         axis=1)
            (test if is_test else train).append(_record(torch.from_numpy(x)[None], ep))
        return train, test, stats


class AvgSource:
    """The all-layer average pseudo-layer per fold: mean over `members` of the fold-z-scored layers.

    Each member layer is read once; its per-task sums give every fold's statistics, and it is added into one float32
    accumulator per fold and split (about 2.4 GB per fold on cache v1, so ~17 GB for 7 folds)."""

    def __init__(self, data: LotoData, members: list[int], folds: list[Fold], chunk_rows: int = 8192, log=print,
                 on_member=None):
        """on_member(layer, {held_out: (mean, floored std)}), optional: called once per member layer with each fold's
        statistics of that layer (the N3 runner uses it to z-score its test features with the same statistics)."""
        self.data, self.members, self.folds = data, [int(l) for l in members], list(folds)
        self.acc: dict[int, dict[str, np.ndarray]] = {}
        self.digests: dict[int, list[str]] = {f.held_out: [] for f in self.folds}
        for i, layer in enumerate(self.members):
            arrays = data.read_layer(layer)
            sums = task_sums(data.episodes, arrays)
            member_stats = {}
            for f in self.folds:
                mean, std, n = fold_stats(sums, f.train_tasks)
                self.digests[f.held_out].append(stats_digest([(mean, std, n)]))
                sd = np.maximum(std, STD_FLOOR)
                member_stats[f.held_out] = (mean, sd)
                acc = self.acc.setdefault(f.held_out, {s: np.zeros(a.shape, np.float32) for s, a in arrays.items()})
                for split, x in arrays.items():
                    if x.shape != acc[split].shape:
                        raise ValueError(f"layer {layer} {split} has shape {x.shape}, earlier layers {acc[split].shape}")
                    for a in range(0, x.shape[0], chunk_rows):
                        acc[split][a:a + chunk_rows] += (x[a:a + chunk_rows].astype(np.float32) - mean) / sd
            if on_member is not None:
                on_member(layer, member_stats)
            del arrays
            log(f"avg: layer {layer} added ({i + 1}/{len(self.members)}) for {len(self.folds)} folds")
        for per_split in self.acc.values():
            for a in per_split.values():
                a /= len(self.members)

    def fold_records(self, fold: Fold, test_horizon: str = "full") -> tuple[list, list, list[str]]:
        import torch
        acc = self.acc[fold.held_out]
        train, test = [], []
        for ep in self.data.episodes.itertuples():
            is_test = int(ep.task_id) == fold.held_out
            stop = _stop(ep, test_horizon if is_test else TRAIN_HORIZON)
            x = acc[ep.split][ep.row_start:stop]
            r = _record(torch.from_numpy(x).view(1, x.shape[0], 1, x.shape[1]), ep)  # a view, no copy
            (test if is_test else train).append(r)
        return train, test, self.digests[fold.held_out]


# ----------------------------------------------------------------------------------------------- training
def holdout_ids(train_records, seed: int, fraction: float = B6_SETTINGS["es_holdout_fraction"]) -> list[str]:
    """Trajectory ids of the B6 early-stopping holdout the probe draws for this seed (same function, same input)."""
    _, held = _holdout_split(list(train_records), fraction, seed)
    return sorted(r["trajectory_ids"][0] for r in held)


def make_probe(overrides: dict | None = None):
    """The locked B6 probe. `overrides` exist for fast tests only; any override makes the probe TEMPORARY."""
    return make_framework_mlp(**(overrides or {}))


def fit_b6(train_records, seed: int, probe=None):
    probe = probe or make_probe()
    return probe.fit(train_records, seed)


def _check_fold_records(fold: Fold, train, test) -> None:
    """Runtime guard: no held-out episode among the training records, only held-out episodes among the test ones."""
    train_tasks = {int(r["task_ids"][0]) for r in train}
    if fold.held_out in train_tasks or not train_tasks <= set(fold.train_tasks):
        raise RuntimeError(f"fold {fold.held_out}: training records contain tasks {sorted(train_tasks)}")
    if {int(r["task_ids"][0]) for r in test} != {fold.held_out}:
        raise RuntimeError(f"fold {fold.held_out}: test records are not exactly the held-out task")


def f3_run_config(output_dir: Path, seed: int, overrides: dict | None = None):
    from failure_prob import fusion_runner as FR
    s = {**F3_SETTINGS, **(overrides or {})}
    keep = {k: v for k, v in s.items() if k != "model"}
    return FR.RunConfig(model=s["model"], output_dir=str(output_dir), seeds=[int(seed)], bootstrap=0, overwrite=True,
                        save_checkpoints=True, memory_check=False, **keep)


def truncate_records(records) -> list[dict]:
    """Views of full-length records cut at B4's horizon min(length, task_min_step), as the fusion runner loads
    seen_val (horizon="task_min_step")."""
    out = []
    for r in records:
        h = min(int(r["mask"].sum()), int(r["task_min_steps"][0]))
        out.append({**r, "features": r["features"][:, :h], "mask": r["mask"][:, :h]})
    return out


def run_f3(train_records, test_records, seed: int, run_dir: Path, overrides: dict | None = None, label: str = "F3"):
    """One F3 fusion_runner run on the fold's records ("train" = 6 training tasks, "seen_val" = the held-out task cut
    at min(length, task_min_step), as the runner loads seen_val). The runner draws its early-stopping holdout from
    "train" (fusion_runner.holdout_split); "seen_val" only feeds its per-epoch learning curve, never the selection
    (early stopping on the train holdout loss is on).

    test_records are FULL length. The trained model (the runner's checkpoint) then scores every held-out step, so the
    saved per-step scores cover each whole rollout; their prefix up to the horizon must equal the runner's own scores.
    Returns (full-length per-step scores of the held-out episodes, the seed's metrics.json)."""
    import torch
    from failure_prob import fusion_runner as FR
    from failure_prob.models import get_model
    cfg = f3_run_config(run_dir, seed, overrides)
    if cfg.select_best_epoch or not cfg.early_stopping_patience:
        raise ValueError("F3 in LOTO must select by early stopping on the training holdout")
    FR.run(cfg, splits={"train": list(train_records), "seen_val": truncate_records(test_records)},
           provenance={"source": "LOTO fold records (fold z-score statistics)", "split_label": "LOTO fold"},
           label=label)
    seed_dir = Path(run_dir) / f"seed{seed}"
    d = FR.load_step_scores(seed_dir / FR.STEP_SCORES)
    pos = {t: i for i, t in enumerate(d.trajectory_ids)}
    runner = [np.asarray(d.step_scores[pos[r["trajectory_ids"][0]]], np.float64) for r in test_records]
    ckpt = torch.load(seed_dir / "model.pt", map_location="cpu")
    model = get_model(ckpt["model"], **ckpt["model_kwargs"])
    model.load_state_dict(ckpt["model_state"])
    full = [x.numpy().astype(np.float64) for x in FR.timestep_logits(model, list(test_records), cfg.batch_size)]
    for r, f, s in zip(test_records, full, runner):
        if len(f) != int(r["mask"].sum()) or not np.allclose(f[:len(s)], s, atol=1e-4, rtol=1e-4):
            raise RuntimeError(f"F3 full-length rescoring of {r['trajectory_ids'][0]} disagrees with the runner's "
                               "scores before the horizon")
    metrics = json.loads((seed_dir / "metrics.json").read_text())
    return full, metrics


# ----------------------------------------------------------------------------------------------- run
@dataclass(frozen=True)
class LotoConfig:
    cache_dir: str
    pool: str = "mean"
    seeds: tuple[int, ...] = tuple(TRAIN_SEEDS)


def _base_doc(cfg: LotoConfig, detector: str, data: LotoData, folds: list[Fold]) -> dict:
    """The part of a detector's config.json every LOTO detector shares (folds, splits, normalization, holdout)."""
    return {"experiment": EXPERIMENT, "detector": detector, "pool": cfg.pool, "cache": data.identity(),
            "folds": [{"held_out": f.held_out, "train_tasks": list(f.train_tasks),
                       "test_trajectory_ids": data.episodes[data.episodes.task_id == f.held_out].trajectory_id.tolist()}
                      for f in folds],
            "splits_read": list(ds.ALLOWED_SPLITS), "train_horizon": TRAIN_HORIZON,
            "eval_horizon": "min(length, task_min_step)", "evaluator": "b4 (failure_prob.engine.episode_metrics)",
            "normalization": "per fold: per-dimension mean / population std over every step row (full length) of the "
                             "6 training tasks' train+seen_val episodes (build_cache norm_stats definition), applied "
                             "as (x - mean) / max(std, 1e-6); cache norm_stats/ never read",
            "early_stopping_holdout": "15% of the fold's training episodes, stratified by task x outcome, drawn with "
                                      "the seed (B6)"}


def _detector_doc(cfg: LotoConfig, detector: str, data: LotoData, folds: list[Fold], probe_overrides, f3_overrides):
    names = data.names
    doc = _base_doc(cfg, detector, data, folds)
    if detector == F3:
        s = {**F3_SETTINGS, **(f3_overrides or {})}
        doc.update(layer=None, layer_name="F3 static_weight_fusion " + "+".join(f"L{l}" for l in s["layers"]),
                   f3_settings=s, temporary=s != F3_SETTINGS,
                   source="docs/results/fusion_F1_F2_F3_F6.md row 21 (F3)")
    else:
        probe = make_probe(probe_overrides)
        doc.update(probe=probe.name, probe_settings=probe.settings(), temporary=bool(probe.temporary))
        if detector == AVG:
            members = ds.avg_layer_members(names)
            doc.update(layer=None, layer_name=ds.AVG_NAME, avg_members=members,
                       avg_definition="mean over members of the fold-z-scored layers (depth sweep S5 definition, "
                                      "fold statistics instead of norm_stats)")
        else:
            layer = layer_of(detector)
            if not 0 <= layer < len(names):
                raise ValueError(f"layer {layer} not in this cache (0..{len(names) - 1})")
            doc.update(layer=layer, layer_name=names[layer])
    return doc


def _check_or_write_config(path: Path, doc: dict) -> dict:
    if path.exists():
        old = json.loads(path.read_text())
        if {k: v for k, v in old.items() if k != "seeds"} != {k: v for k, v in doc.items() if k != "seeds"}:
            raise ValueError(f"{path.parent} holds a different configuration ({path}); use another --out folder")
        doc = {**doc, "seeds": sorted(set(old.get("seeds", [])) | set(doc["seeds"]))}
    ds._write_json_atomic(path, doc)
    return doc


def row_path(det_dir: Path, task: int, seed: int) -> Path:
    return Path(det_dir) / "rows" / f"task{int(task)}_seed{int(seed)}.json"


def check_row(path: Path, detector: str, task: int, seed: int) -> tuple[bool, str]:
    try:
        row = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        return False, f"unreadable ({type(e).__name__})"
    if not isinstance(row, dict) or (row.get("detector"), row.get("held_out_task"), row.get("seed")) != (detector, task, seed):
        return False, "detector/task/seed do not match the file name"
    if row.get("completed") is not True:
        return False, "not marked completed"
    if not ds.scores_path(path).exists():
        return False, "its scores file is missing"
    return True, ""


def _json_safe(v):
    return None if isinstance(v, float) and math.isnan(v) else v


def run_detector(cfg: LotoConfig, detector: str, out_root: Path, loader: Path = ds.DEFAULT_LOADER,
                 overwrite: bool = False, log=print, on_progress=None, probe_overrides: dict | None = None,
                 f3_overrides: dict | None = None) -> list[dict]:
    """All folds x cfg.seeds of one detector. Reuses completed rows (and logs it); returns the rows computed now.

    probe_overrides / f3_overrides are for tests only: anything but the locked settings is marked TEMPORARY."""
    detector = parse_detector(detector)
    out_root = Path(out_root)
    det_dir = out_root / detector
    data = LotoData(cfg.cache_dir, loader, cfg.pool, log=log, on_progress=on_progress)
    folds = make_folds(data.tasks)
    log(f"LOTO {detector}: {len(data.episodes)} seen episodes, tasks {data.tasks}, {len(folds)} folds, "
        f"seeds {list(cfg.seeds)}")
    doc = _detector_doc(cfg, detector, data, folds, probe_overrides, f3_overrides)
    doc["seeds"] = sorted(int(s) for s in cfg.seeds)
    ds._mkdir_shared(out_root)
    ds._mkdir_shared(det_dir)
    ds.move_aside_stale_temp_files(det_dir, log)
    doc = _check_or_write_config(det_dir / "config.json", doc)

    todo: dict[int, list[int]] = {}
    for f in folds:
        for seed in cfg.seeds:
            path = row_path(det_dir, f.held_out, seed)
            if path.exists():
                ok, reason = check_row(path, detector, f.held_out, int(seed))
                if overwrite:
                    ds._discard(path, "--overwrite given", log)
                elif ok:
                    log(f"{detector} task {f.held_out} seed {seed}: reusing completed row ({path})")
                    continue
                else:
                    ds._discard(path, reason, log)
            todo.setdefault(f.held_out, []).append(int(seed))
    if not todo:
        log(f"{detector}: every fold and seed reused; nothing to compute")
        write_rows_csv(det_dir)
        return []

    t0 = time.time()
    if detector == AVG:
        source = AvgSource(data, doc["avg_members"], [f for f in folds if f.held_out in todo], log=log)
    elif detector == F3:
        source = LayerSource(data, doc["f3_settings"]["layers"])
    else:
        source = LayerSource(data, [doc["layer"]])
    load_s = time.time() - t0
    log(f"{detector}: features loaded in {load_s:.1f} s")
    probe = None if detector == F3 else make_probe(probe_overrides)
    rows = []
    for f in folds:
        if f.held_out not in todo:
            continue
        t1 = time.time()
        train, test, stats = source.fold_records(f, "full")   # held-out scores cover every step of each rollout
        _check_fold_records(f, train, test)
        digest = stats_digest(stats) if detector != AVG else hashlib.sha256("".join(stats).encode()).hexdigest()[:16]
        n_stat_rows = int(stats[0][2]) if detector != AVG else int(sum(r["features"].shape[1] for r in train))
        prep_s = time.time() - t1
        labels = np.array([float(r["labels"].reshape(-1)[0]) for r in test])
        eps = data.episodes.set_index("trajectory_id")
        ids = [r["trajectory_ids"][0] for r in test]
        horizons = np.array([min(int(eps.at[t, "length"]), int(eps.at[t, "task_min_step"])) for t in ids],
                            dtype=np.int64)
        task_ids = np.full(len(test), f.held_out, dtype=np.int64)
        settings = doc.get("f3_settings") or doc.get("probe_settings")
        for seed in todo[f.held_out]:
            hold = holdout_ids(train, seed, settings["es_holdout_fraction"]) if settings["early_stopping_patience"] else []
            if {int(eps.at[t, "task_id"]) for t in hold} & {f.held_out}:
                raise RuntimeError("early-stopping holdout contains the held-out task")   # cannot happen
            t2 = time.time()
            if detector == F3:
                run_dir = det_dir / "fusion_runs" / f"task{f.held_out}_seed{seed}"
                scores, fr_metrics = run_f3(train, test, seed, run_dir, f3_overrides,
                                            label=f"LOTO F3 held-out task {f.held_out}")
                fit_info = {k: fr_metrics.get(k) for k in ("chosen_epoch", "epochs_run", "selection",
                                                           "n_fit_rollouts", "n_holdout_rollouts",
                                                           "trainable_parameters", "layer_weights")}
                if fit_info["n_holdout_rollouts"] != len(hold):
                    raise RuntimeError("fusion_runner's holdout differs from the fold holdout")
            else:
                fitted = probe.fit(train, seed)
                scores = fitted.step_scores(test)
                fit_info = dict(fitted.fit_info)
                fit_info.pop("train_loss", None)
            fit_s = time.time() - t2
            scores = [np.asarray(x, np.float32).astype(np.float64) for x in scores]   # exactly what is saved
            data_in = EvalInput(scores, labels, horizons, task_ids, ids)
            ep_scores = episode_scores(scores, horizons)
            roc, pr, tpr = _ranking_metrics(labels.astype(int), ep_scores)
            path = row_path(det_dir, f.held_out, seed)
            save_scores(ds.scores_path(path), data_in, ep_scores)   # before the row: a completed row has scores
            row = {"experiment": EXPERIMENT, "detector": detector, "layer": doc.get("layer"),
                   "layer_name": doc["layer_name"], "held_out_task": f.held_out, "seed": int(seed),
                   "train_tasks": list(f.train_tasks), "TEMPORARY": bool(doc["temporary"]),
                   "n_train_rollouts": len(train), "n_train_steps": int(sum(r["features"].shape[1] for r in train)),
                   "n_holdout_rollouts": len(hold), "holdout_trajectory_ids": hold,
                   "n_test_rollouts": len(test), "n_test_failures": int(labels.sum()),
                   "fold_stats_digest": digest, "fold_stats_rows": n_stat_rows,
                   "heldout_roc_auc": _json_safe(roc), "heldout_pr_auc": _json_safe(pr),
                   "heldout_tpr_at_5_fpr": _json_safe(tpr),
                   "fit": json.dumps(fit_info, sort_keys=True, default=str),
                   "load_s": round(load_s, 2), "prep_s": round(prep_s, 2), "fit_s": round(fit_s, 2),
                   "peak_rss_gb": round(ds._peak_rss_gb(), 2), "threads": ds._threads(),
                   "cache_version": doc["cache"]["cache_version"],
                   "cache_manifest_sha256": doc["cache"]["manifest_sha256"], "git_commit": ds._git_commit(),
                   "torch": ds._torch_version(), "scores_file": ds.scores_path(path).name,
                   **ds._job_identity(), "written_utc": ds._utc_now(), "completed": True}
            ds._write_json_atomic(path, row)
            shown = "n/a (one outcome)" if math.isnan(roc) else f"{roc:.3f}"
            log(f"{detector} task {f.held_out} seed {seed}: held-out ROC-AUC {shown} (fit {fit_s:.1f} s, "
                f"peak RSS {row['peak_rss_gb']} GB)" + ("  [TEMPORARY settings]" if row["TEMPORARY"] else ""))
            rows.append(row)
        del train, test
        if isinstance(source, AvgSource):
            source.acc.pop(f.held_out, None)                       # this fold's average is no longer needed
    write_rows_csv(det_dir)
    return rows


def save_scores(path: Path, data: EvalInput, ep_scores: np.ndarray) -> None:
    """The held-out task's OOF scores: per-step scores of every episode up to its FULL length (flat float32
    `step_scores` + `offsets`, the depth sweep's layout, readable with depth_sweep.load_eval_input), labels, B4
    horizons, task and trajectory ids, and `episode_scores` (B4: max step score over [0, horizon))."""
    lengths = np.array([len(x) for x in data.step_scores], dtype=np.int64)
    ds._write_npz_atomic(path, step_scores=np.concatenate([np.asarray(x, np.float32).reshape(-1)
                                                           for x in data.step_scores]),
                         offsets=np.concatenate([[0], np.cumsum(lengths)]), labels=np.asarray(data.labels, np.float32),
                         horizons=np.asarray(data.horizons, np.int64), task_ids=np.asarray(data.task_ids, np.int64),
                         trajectory_ids=np.asarray(data.trajectory_ids, dtype=str),
                         episode_scores=np.asarray(ep_scores, np.float64))


def load_rows(det_dir: Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted((Path(det_dir) / "rows").glob("task*_seed*.json"))]


def write_rows_csv(det_dir: Path) -> Path | None:
    import pandas as pd
    rows = load_rows(det_dir)
    if not rows:
        return None
    df = pd.DataFrame(rows).drop(columns=[c for c in ds.JOB_FIELDS if c in rows[0]], errors="ignore")
    df = df.drop(columns=["holdout_trajectory_ids"]).sort_values(["held_out_task", "seed"])
    path = Path(det_dir) / "rows.csv"
    tmp = path.with_name(".rows.csv.tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)
    ds._share(path)
    return path


# ----------------------------------------------------------------------------------------------- metrics
def rank_auc(y: np.ndarray, s: np.ndarray) -> float:
    """ROC-AUC via ranks (ties count half): equal to sklearn's roc_auc_score / B4's roc_auc. NaN for one class."""
    from scipy.stats import rankdata
    y = np.asarray(y).astype(int)
    n1 = int(y.sum())
    n0 = y.size - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def oof_metrics(y: np.ndarray, s: np.ndarray, tasks: np.ndarray) -> dict:
    """Pooled metrics over concatenated OOF episode scores (B4's ranking metrics) and per-task ROC-AUC."""
    roc, pr, tpr = _ranking_metrics(np.asarray(y).astype(int), np.asarray(s, np.float64))
    per_task = {int(t): rank_auc(y[tasks == t], s[tasks == t]) for t in np.unique(tasks)}
    vals = [v for v in per_task.values() if not math.isnan(v)]
    return {"roc_auc": roc, "pr_auc": pr, "tpr_at_5_fpr": tpr,
            "roc_auc_taskmean": float(np.mean(vals)) if vals else float("nan"), "per_task": per_task}


def stratified_resamples(strata: np.ndarray, n: int, seed: int = 0):
    """n resamples of episode indices, drawn with replacement separately inside each stratum (counts kept)."""
    groups = [np.flatnonzero(strata == k) for k in np.unique(strata)]
    rng = np.random.default_rng(seed)
    for _ in range(n):
        yield np.concatenate([rng.choice(g, len(g)) for g in groups])


def make_strata(labels: np.ndarray, tasks: np.ndarray, kind: str = "task_outcome") -> np.ndarray:
    if kind == "outcome":                     # the depth sweep's scheme
        return np.asarray(labels).astype(int)
    if kind == "task_outcome":                # LOTO default: also keeps every task's class counts
        return np.asarray(tasks).astype(np.int64) * 2 + np.asarray(labels).astype(int)
    raise ValueError(f"strata must be 'outcome' or 'task_outcome', got {kind!r}")


def percentile_ci(v, ci: float) -> tuple[float, float]:
    v = np.asarray(v, np.float64)
    v = v[np.isfinite(v)]
    if not v.size:
        return float("nan"), float("nan")
    return float(np.percentile(v, 100 * (1 - ci) / 2)), float(np.percentile(v, 100 * (1 + ci) / 2))


def bootstrap_p_two_sided(diffs) -> float:
    """Two-sided bootstrap p for "difference = 0": 2 x the smaller tail share (<= 0 or >= 0), at most 1."""
    d = np.asarray(diffs, np.float64)
    d = d[np.isfinite(d)]
    if not d.size:
        return float("nan")
    return float(min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0))))


@dataclass
class OOF:
    """One detector's OOF episode scores: scores[seed] aligned to `ids` (the canonical episode order)."""
    detector: str
    layer: int | None
    layer_name: str
    temporary: bool
    ids: list[str]
    labels: np.ndarray
    tasks: np.ndarray
    scores: dict[int, np.ndarray]


def load_oof(det_dir: Path, log=print) -> OOF | None:
    """Concatenate a detector's fold rows per seed. Seeds missing a fold are left out (logged). Checks that every
    expected seen episode is scored exactly once per seed."""
    det_dir = Path(det_dir)
    conf = json.loads((det_dir / "config.json").read_text())
    folds = conf["folds"]
    ids = [t for f in folds for t in f["test_trajectory_ids"]]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{det_dir}: an episode is in two folds")
    scores, labels, tasks = {}, None, None
    for seed in conf["seeds"]:
        parts = []
        for f in folds:
            p = ds.scores_path(row_path(det_dir, f["held_out"], seed))
            ok, _ = check_row(row_path(det_dir, f["held_out"], seed), conf["detector"], f["held_out"], seed)
            if not ok:
                parts = None
                break
            parts.append(ds.load_eval_input(p))
        if parts is None:
            log(f"{conf['detector']} seed {seed}: not every fold is complete; left out")
            continue
        got = [t for d in parts for t in d.trajectory_ids]
        if got != ids or len(set(got)) != len(got):
            raise ValueError(f"{det_dir} seed {seed}: OOF episodes do not match the folds (each exactly once)")
        s = np.concatenate([episode_scores(d.step_scores, d.horizons) for d in parts])
        y = np.concatenate([np.asarray(d.labels) for d in parts]).astype(int)
        t = np.concatenate([np.asarray(d.task_ids) for d in parts]).astype(np.int64)
        if labels is not None and (not np.array_equal(labels, y) or not np.array_equal(tasks, t)):
            raise ValueError(f"{det_dir}: seeds disagree on labels or tasks")
        labels, tasks, scores[int(seed)] = y, t, s
    if not scores:
        return None
    return OOF(conf["detector"], conf.get("layer"), conf["layer_name"], bool(conf.get("temporary")), ids, labels,
               tasks, scores)


def _seed_mean(oof: OOF, idx=None) -> dict:
    per = []
    for s in oof.scores.values():
        if idx is None:
            per.append(oof_metrics(oof.labels, s, oof.tasks))
        else:
            per.append(oof_metrics(oof.labels[idx], s[idx], oof.tasks[idx]))
    out = {k: float(np.nanmean([m[k] for m in per])) if not all(math.isnan(m[k]) for m in per) else float("nan")
           for k in METRICS}
    out["per_task"] = {t: float(np.nanmean([m["per_task"][t] for m in per])) for t in per[0]["per_task"]}
    return out


def evaluate_oofs(oofs: list[OOF], reference: str = REFERENCE, n_boot: int = 1000, ci: float = 0.95,
                  seed: int = 0, strata: str = "task_outcome") -> dict:
    """Point metrics per seed, bootstrap CIs of the seed-mean metrics, and paired differences vs `reference`.

    Every detector is resampled with the SAME episode indices in each resample (stratified by `strata`), so the
    differences against the reference are paired; within a detector, every seed uses the same indices too."""
    base = oofs[0]
    for o in oofs[1:]:
        if o.ids != base.ids or not np.array_equal(o.labels, base.labels):
            raise ValueError(f"{o.detector} was scored on different episodes than {base.detector}")
    point = {o.detector: {s: oof_metrics(o.labels, sc, o.tasks) for s, sc in o.scores.items()} for o in oofs}
    boots: dict[str, dict[str, list]] = {o.detector: {k: [] for k in METRICS} for o in oofs}
    task_boots: dict[str, dict[int, list]] = {o.detector: {int(t): [] for t in np.unique(o.tasks)} for o in oofs}
    if n_boot > 0:
        for idx in stratified_resamples(make_strata(base.labels, base.tasks, strata), n_boot, seed):
            for o in oofs:
                m = _seed_mean(o, idx)
                for k in METRICS:
                    boots[o.detector][k].append(m[k])
                for t, v in m["per_task"].items():
                    task_boots[o.detector][t].append(v)
    paired = {}
    ref = next((o for o in oofs if o.detector == reference), None)
    if ref is not None:
        ref_point = _seed_mean(ref)
        for o in oofs:
            if o.detector == reference:
                continue
            mine = _seed_mean(o)
            paired[o.detector] = {}
            for k in PAIRED_METRICS:
                d = np.asarray(boots[o.detector][k]) - np.asarray(boots[reference][k])
                paired[o.detector][k] = {"delta": mine[k] - ref_point[k], "ci": percentile_ci(d, ci),
                                         "p_two_sided": bootstrap_p_two_sided(d),
                                         "frac_not_better": float(np.mean(d[np.isfinite(d)] <= 0)) if d.size else
                                         float("nan"), "n_resamples": int(np.isfinite(d).sum())}
    return {"point": point, "boots": boots, "task_boots": task_boots, "paired": paired, "ci": ci, "n_boot": n_boot,
            "strata": strata, "reference": reference if ref is not None else None}


# ----------------------------------------------------------------------------------------------- aggregate
NOTE_POOLED = ("pooled OOF ROC-AUC concatenates scores from 7 differently trained models (one per held-out task), "
               "so it also rewards score calibration across folds; the task-mean ROC-AUC does not")


def _sort_key(det: str):
    if det.startswith("L") and det[1:].isdigit():
        return (0, int(det[1:]), "")
    return (1, 0, "") if det == AVG else ((2, 0, "") if det == F3 else (3, 0, det))


def aggregate(out_root: Path, reference: str = REFERENCE, bootstrap: int = 1000, ci: float = 0.95, seed: int = 0,
              strata: str = "task_outcome", plot: bool = True, log=print, extra_dirs=()) -> dict:
    """summary.csv, per_task.csv, paired_vs_<reference>.csv, oof_rows.csv, oof_episode_scores.csv and the LOTO depth
    curve from every detector folder under out_root. Returns the paths written.

    extra_dirs: detector folders of another LOTO output (e.g. the first-pass L00-L33/avg/F3 for the EM+L second pass),
    read only and included in the tables; a detector folder under out_root wins over an extra one of the same name."""
    import pandas as pd
    out_root = Path(out_root)
    local = {p.parent.name: p.parent for p in out_root.glob("*/config.json")}
    det_dirs = {Path(d).name: Path(d) for d in extra_dirs if (Path(d) / "config.json").exists()}
    det_dirs.update(local)
    dets = sorted(det_dirs, key=_sort_key)
    if not dets:
        raise FileNotFoundError(f"no detector folders under {out_root}")
    oofs, all_rows = [], []
    for det in dets:
        if det in local:
            ds.move_aside_stale_temp_files(out_root / det, log)
        all_rows += load_rows(det_dirs[det])
        o = load_oof(det_dirs[det], log)
        if o is None:
            log(f"{det}: no seed has every fold; left out of the tables")
        else:
            oofs.append(o)
    if not oofs:
        raise ValueError("no detector has a complete seed")
    written = {}
    rows_df = pd.DataFrame(all_rows).drop(columns=[c for c in ds.JOB_FIELDS + ("holdout_trajectory_ids",)
                                                   if c in pd.DataFrame(all_rows).columns])
    rows_df.to_csv(out_root / "oof_rows.csv", index=False)
    written["oof_rows"] = out_root / "oof_rows.csv"
    ep = []
    for o in oofs:
        for s, sc in o.scores.items():
            ep.append(pd.DataFrame({"detector": o.detector, "seed": s, "trajectory_id": o.ids, "task_id": o.tasks,
                                    "failure": o.labels, "episode_score": sc}))
    pd.concat(ep).to_csv(out_root / "oof_episode_scores.csv", index=False)
    written["oof_episode_scores"] = out_root / "oof_episode_scores.csv"

    log(f"bootstrap: {bootstrap} resamples (strata {strata}) for {len(oofs)} detectors")
    t0 = time.time()
    ev = evaluate_oofs(oofs, reference, bootstrap, ci, seed, strata)
    log(f"bootstrap done in {time.time() - t0:.0f} s")
    pct = f"{round(ci * 100):d}"
    summary, per_task = [], []
    for o in oofs:
        pts = ev["point"][o.detector]
        r = {"detector": o.detector, "layer": o.layer, "layer_name": o.layer_name, "TEMPORARY": o.temporary,
             "n_seeds": len(pts), "seeds": " ".join(map(str, sorted(pts))), "n_episodes": len(o.ids),
             "n_failures": int(o.labels.sum()), "n_tasks": len(np.unique(o.tasks))}
        for k in METRICS:
            v = np.array([m[k] for m in pts.values()], np.float64)
            r[f"{k}_mean"] = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
            r[f"{k}_std"] = float(np.std(v[np.isfinite(v)], ddof=1)) if np.isfinite(v).sum() > 1 else float("nan")
            r[f"{k}_ci{pct}_low"], r[f"{k}_ci{pct}_high"] = percentile_ci(ev["boots"][o.detector][k], ci)
            for s, m in sorted(pts.items()):
                r[f"{k}_seed{s}"] = m[k]
        tasks = sorted(next(iter(pts.values()))["per_task"])
        for t in tasks:
            v = np.array([m["per_task"][t] for m in pts.values()], np.float64)
            r[f"roc_auc_task{t}"] = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
            sel = o.tasks == t
            lo, hi = percentile_ci(ev["task_boots"][o.detector][t], ci)
            per_task.append({"detector": o.detector, "layer": o.layer, "layer_name": o.layer_name, "task_id": t,
                             "n_episodes": int(sel.sum()), "n_failures": int(o.labels[sel].sum()),
                             "roc_auc_mean": r[f"roc_auc_task{t}"],
                             "roc_auc_std": float(np.std(v[np.isfinite(v)], ddof=1)) if np.isfinite(v).sum() > 1
                             else float("nan"), f"roc_auc_ci{pct}_low": lo, f"roc_auc_ci{pct}_high": hi,
                             **{f"roc_auc_seed{s}": m["per_task"][t] for s, m in sorted(pts.items())}})
        r["bootstrap_resamples"] = ev["n_boot"]
        r["bootstrap_strata"] = strata
        r["note"] = NOTE_POOLED
        summary.append(r)
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(out_root / "summary.csv", index=False)
    pd.DataFrame(per_task).to_csv(out_root / "per_task.csv", index=False)
    written.update(summary=out_root / "summary.csv", per_task=out_root / "per_task.csv")
    if ev["reference"] is None:
        log(f"no complete {reference} detector: paired comparisons skipped")
    else:
        paired = []
        for det, by_metric in ev["paired"].items():
            for k, p in by_metric.items():
                paired.append({"detector": det, "reference": reference, "metric": k, "delta": p["delta"],
                               f"delta_ci{pct}_low": p["ci"][0], f"delta_ci{pct}_high": p["ci"][1],
                               "p_two_sided": p["p_two_sided"], "frac_resamples_not_better": p["frac_not_better"],
                               "n_resamples": p["n_resamples"], "bootstrap_strata": strata,
                               "pairing": "same episodes and resample indices for both; seed-mean metric of each"})
        name = f"paired_vs_{reference}.csv"
        pd.DataFrame(paired).to_csv(out_root / name, index=False)
        written["paired"] = out_root / name
    if plot:
        written["plot"] = plot_depth_curve(summary_df, out_root / "loto_depth_curve.png", ci, bootstrap)
    for path in [out_root, *out_root.glob("*")]:
        ds._share(path)
    return written


def missing(out_root: Path, detectors: list[str], seeds=None) -> dict[str, list[str]]:
    """{detector: ['task1_seed0', ...]} for every expected row that is not completed (or no folder at all)."""
    out = {}
    for det in detectors:
        d = Path(out_root) / det
        if not (d / "config.json").exists():
            out[det] = ["(not run)"]
            continue
        conf = json.loads((d / "config.json").read_text())
        want = []
        for f in conf["folds"]:
            for s in (seeds if seeds is not None else conf["seeds"]):
                if not check_row(row_path(d, f["held_out"], s), det, f["held_out"], s)[0]:
                    want.append(f"task{f['held_out']}_seed{s}")
        if want:
            out[det] = want
    return out


def plot_depth_curve(summary, path: Path, ci: float = 0.95, n_boot: int = 0) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pct = f"{round(ci * 100):d}"
    blue, orange, aqua, yellow, ink, muted = "#257de0", "#f47230", "#00b894", "#f2a600", "#1f2937", "#6b7280"
    layers = summary[summary.detector.str.startswith("L")].copy()
    layers["layer"] = layers.layer.astype(int)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    if len(layers):
        main, side = ds.plot_positions(layers[["layer", "layer_name"]])
        s = layers.set_index("layer")
        n_ep, n_tasks = int(layers.n_episodes.max()), int(layers.n_tasks.max())
        for col, color, label in (("roc_auc", blue, f"pooled OOF ROC-AUC ({n_ep} episodes)"),
                                  ("roc_auc_taskmean", orange, f"task-mean ROC-AUC ({n_tasks} held-out tasks)")):
            m = s.loc[main, f"{col}_mean"].to_numpy()
            sd = np.nan_to_num(s.loc[main, f"{col}_std"].to_numpy())
            ax.plot(main, m, marker="o", ms=4, lw=2, color=color, label=f"{label}, mean over seeds", zorder=3)
            ax.fill_between(main, m - sd, m + sd, color=color, alpha=0.15, lw=0)
            lo, hi = s.loc[main, f"{col}_ci{pct}_low"].to_numpy(), s.loc[main, f"{col}_ci{pct}_high"].to_numpy()
            if np.isfinite(lo).any():
                ax.errorbar(main, m, yerr=np.vstack([m - lo, hi - m]), fmt="none", ecolor=color, elinewidth=0.8, capsize=2,
                            alpha=0.6)
            for layer, xs in side.items():
                v = float(s.loc[layer, f"{col}_mean"])
                ax.plot([xs], [v], marker="D", ms=7, mfc="white", mec=color, mew=1.5, ls="none", zorder=4,
                        label=f"L{layer} ({s.loc[layer, 'layer_name']}): block before the final norm"
                        if col == "roc_auc" else None)
        ax.set_xticks(main)
    by = summary.set_index("detector")
    for det, color, style, text in ((AVG, aqua, "-.", "all-layer average (fold z-scored L1-31 + L33)"),
                                    (F3, yellow, "--", None), (EMLF3, "#7c3aed", ":", None),
                                    (EMLSCORE, "#db2777", (0, (5, 1, 1, 1)), None)):
        if det in by.index:
            text = text or str(by.loc[det, "layer_name"])
            v = float(by.loc[det, "roc_auc_mean"])
            ax.axhline(v, ls=style, lw=1.5, color=color, zorder=2, label=f"{text}, pooled: {v:.3f}")
    ax.set_xlabel("layer index (0 = embeddings, 32 = final layer after the norm = SAFE's feature; "
                  "diamond = block 32 before the norm)", color=ink)
    ax.set_ylabel("ROC-AUC (out of fold)", color=ink)
    ax.tick_params(axis="x", labelsize=7, colors=muted)
    ax.tick_params(axis="y", colors=muted)
    ax.grid(alpha=0.25)
    for side_ in ("top", "right"):
        ax.spines[side_].set_visible(False)
    ax.legend(fontsize=7, loc="best", frameon=False)
    temporary = bool(summary.TEMPORARY.any())
    title = "Leave-one-task-out over the seen tasks: B6 probe per layer, B4 scorer"
    ax.set_title(("TEMPORARY settings: NOT A RESULT\n" if temporary else "") + title, fontsize=9,
                 color="#b91c1c" if temporary else ink)
    fig.text(0.01, 0.01, f"Bands: ± std over seeds; bars: {pct}% stratified bootstrap CI over episodes "
                         f"({n_boot} resamples). Pooled OOF AUC mixes scores of {int(summary.n_tasks.max())} differently "
                         "trained models (one per held-out task).",
             fontsize=7, color=muted, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
