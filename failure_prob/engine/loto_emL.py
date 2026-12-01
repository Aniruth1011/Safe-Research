"""EM+L, the pre-registered second pass of W1 LOTO: one early-middle layer plus one late layer, chosen per outer fold
by a nested (inner) leave-one-task-out over that fold's 6 training tasks, then combined two ways.

For each OUTER fold k (held-out seen task k, training tasks T_k = the other 6):
  1. Inner selection. For every candidate layer l in EM = {1..20} and LATE = {27..33} and every inner held-out task
     j in T_k: train the locked B6 probe on the 5 tasks T_k - {j} (z-score statistics and the B6 early-stopping
     holdout from those 5 tasks only, as the outer runner does with 6) and score task j (B4). The 6 inner folds give
     one inner OOF score for each of the ~300 episodes of T_k; the candidate's inner AUC is the pooled ROC-AUC of
     those scores, averaged over the seeds. em*(k) = argmax over EM, late*(k) = argmax over LATE; candidates within
     0.1 percentage points (0.001 ROC-AUC) of the best count as tied and the LATER layer wins (choose_layer).
     Task k is in none of this: not in any inner training set, statistics, holdout, or inner test set.
  2. Combiners, trained on T_k exactly as the outer runner trains (fold statistics and holdout from T_k), scored on k:
       EMLF3     Dhyan's F3 static-weight fusion (loto.F3_SETTINGS: proj_dim 64, lr 3e-4, dropout 0.1, wd 0, the rest
                 B6) on the two layers [em*(k), late*(k)] instead of [3, 21, 31], through loto.run_f3.
       EMLscore  the B6 probe trained separately on em*(k) and on late*(k); each probe's held-out step scores are
                 z-scored with the mean / population std of that probe's step scores over every step (full length)
                 of the 6 training tasks' episodes (the training fold only); combined step score = the mean of the two;
                 episode score = B4 max over [0, min(length, task_min_step)).

Shared pair models (an exact shortcut, not an approximation): the inner model for (outer k, inner j) trains on the 5
tasks "seen minus {k, j}", which is also the training set of (outer j, inner k). Training records, statistics, holdout
and seed are then identical, so the model is identical; it is trained ONCE per unordered pair {a, b} and seed, and it
scores a and b in separate calls (exactly as an unshared run would score one task). Outer fold k's inner table uses
only the scores of the j side. inner_fold_direct() is the unshared reference definition; tests check both agree and
that perturbing task k leaves fold k's inner table and chosen layers unchanged. 7 tasks -> 21 pairs per layer and seed
instead of 42 inner folds.

Outputs under <out> (the EM+L folder; the first-pass LOTO folder is only read, by `aggregate --base-out`):
    inner/L{l}/config.json                         layer, probe, cache identity, tasks, pairs; reruns must match it
    inner/L{l}/rows/excl{a}-{b}_seed{S}.json       one pair model: train tasks, holdout ids, stats digest, fit info
    inner/L{l}/rows/excl{a}-{b}_seed{S}.scores.npz its full-length step scores on tasks a and b (loto.save_scores)
    inner/L{l}/inner_auc.csv                       inner pooled / task-mean AUC per (outer fold, seed)
    selection/selection.json, selection.csv, inner_table.csv   chosen layers per outer fold + every candidate's AUCs
    EMLF3/, EMLscore/                              detector folders in the loto.run_detector layout (config.json,
                                                   rows/task{T}_seed{S}.json + .scores.npz, rows.csv), so
                                                   loto.aggregate / missing work unchanged
    EMLF3/fusion_runs/task{T}_seed{S}/             the fusion runner's own output
    EMLscore/components/task{T}_seed{S}_L{l}.npz   each probe's step scores on the training episodes (for the
                                                   statistics) and on the held-out task, and the statistics
Only train and seen_val are read (loto.LotoData / depth_sweep.SeenOnlyCache); unseen_test never; norm_stats/ never.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np

from failure_prob.engine import depth_sweep as ds
from failure_prob.engine import loto as L
from failure_prob.engine.episode_metrics import _ranking_metrics, episode_scores
from failure_prob.engine.sweep_plugins import EvalInput

EXPERIMENT = "W1_loto_emL"
EM_LAYERS = tuple(range(1, 21))          # pre-registered early-middle candidates
LATE_LAYERS = tuple(range(27, 34))       # pre-registered late candidates
CANDIDATES = EM_LAYERS + LATE_LAYERS     # inner Slurm array order: index 0-19 = L1-L20, 20-26 = L27-L33
TIE_TOLERANCE = 0.001                    # 0.1 percentage points of ROC-AUC: within it -> the later layer
TIE_RULE = ("argmax of the seed-mean inner pooled ROC-AUC; candidates within 0.1 pp (0.001) of the best are tied "
            "and the later layer wins")
COMBINERS = (L.EMLF3, L.EMLSCORE)        # run array order: 0 = EMLF3, 1 = EMLscore
SCORE_STD_FLOOR = 1e-6
INNER_DIR, SELECTION_DIR = "inner", "selection"
SELECTION_FILE = "selection.json"


class Incomplete(RuntimeError):
    """Inner results are missing: {layer: ['outer 4 seed 0', ...]}."""

    def __init__(self, missing: dict):
        self.missing = missing
        super().__init__(f"inner selection incomplete for {len(missing)} candidate layer(s): "
                         + "; ".join(f"L{l:02d}: {', '.join(v[:4])}{' ...' if len(v) > 4 else ''}"
                                     for l, v in sorted(missing.items())))


# ----------------------------------------------------------------------------------------------- indices and rules
def candidate_for_index(index: int, candidates=CANDIDATES) -> int:
    if not 0 <= int(index) < len(candidates):
        raise ValueError(f"inner array index {index} outside 0..{len(candidates) - 1}")
    return int(candidates[int(index)])


def combiner_for_index(index: int) -> str:
    if not 0 <= int(index) < len(COMBINERS):
        raise ValueError(f"combiner array index {index} outside 0..{len(COMBINERS) - 1} (0 = EMLF3, 1 = EMLscore)")
    return COMBINERS[int(index)]


def choose_layer(aucs: dict, tolerance: float = TIE_TOLERANCE) -> int:
    """The pre-registered rule: the best (seed-mean inner) ROC-AUC wins; every candidate within `tolerance` (0.1 pp)
    of the best counts as tied, and the LATEST tied layer is chosen. Non-finite AUCs are not eligible."""
    vals = {int(l): float(v) for l, v in aucs.items() if v is not None and np.isfinite(v)}
    if not vals:
        raise ValueError("no candidate layer has a finite inner ROC-AUC")
    best = max(vals.values())
    return max(l for l, v in vals.items() if best - v <= tolerance + 1e-12)


def pair_key(a, b) -> tuple[int, int]:
    a, b = int(a), int(b)
    if a == b:
        raise ValueError("a pair needs two different tasks")
    return (a, b) if a < b else (b, a)


def _digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


# ----------------------------------------------------------------------------------------------- records
def task_records(source: L.LayerSource, train_tasks, test_tasks, test_horizon: str = "full"):
    """(train records, {test task: records}, per-layer statistics), z-scored with statistics over `train_tasks` only
    (loto.fold_stats: sums of per-task sums). Episodes of tasks in neither set are never built. With the 6 training
    tasks of an outer fold and its held-out task this equals LayerSource.fold_records (tested)."""
    import torch
    train_tasks = tuple(sorted(int(t) for t in train_tasks))
    test_tasks = tuple(sorted(int(t) for t in test_tasks))
    if set(train_tasks) & set(test_tasks):
        raise ValueError(f"train tasks {train_tasks} and test tasks {test_tasks} overlap")
    stats = [L.fold_stats(s, train_tasks) for s in source.sums]
    train, test = [], {t: [] for t in test_tasks}
    for ep in source.data.episodes.itertuples():
        task = int(ep.task_id)
        if task in train_tasks:
            dest, stop = train, L._stop(ep, L.TRAIN_HORIZON)
        elif task in test:
            dest, stop = test[task], L._stop(ep, test_horizon)
        else:
            continue
        x = np.stack([L.zscore(a[ep.split][ep.row_start:stop], m, s) for a, (m, s, _) in zip(source.arrays, stats)],
                     axis=1)
        dest.append(L._record(torch.from_numpy(x)[None], ep))
    return train, test, stats


def _tasks_of(records) -> set[int]:
    return {int(r["task_ids"][0]) for r in records}


def _eval_input(records, scores, episodes) -> EvalInput:
    ids = [r["trajectory_ids"][0] for r in records]
    labels = np.array([float(r["labels"].reshape(-1)[0]) for r in records])
    horizons = np.array([min(int(episodes.at[t, "length"]), int(episodes.at[t, "task_min_step"])) for t in ids],
                        dtype=np.int64)
    tasks = np.array([int(r["task_ids"][0]) for r in records], dtype=np.int64)
    return EvalInput([np.asarray(x, np.float32).astype(np.float64) for x in scores], labels, horizons, tasks, ids)


def _concat(parts: list[EvalInput]) -> EvalInput:
    return EvalInput([x for p in parts for x in p.step_scores], np.concatenate([np.asarray(p.labels) for p in parts]),
                     np.concatenate([np.asarray(p.horizons) for p in parts]),
                     np.concatenate([np.asarray(p.task_ids) for p in parts]),
                     [t for p in parts for t in p.trajectory_ids])


def _select(d: EvalInput, task: int) -> EvalInput:
    idx = [i for i, t in enumerate(d.task_ids) if int(t) == int(task)]
    return EvalInput([d.step_scores[i] for i in idx], np.asarray(d.labels)[idx], np.asarray(d.horizons)[idx],
                     np.asarray(d.task_ids)[idx], [d.trajectory_ids[i] for i in idx])


# ----------------------------------------------------------------------------------------------- inner selection
def inner_layer_dir(out_root, layer: int) -> Path:
    return Path(out_root) / INNER_DIR / f"L{int(layer):02d}"


def pair_row_path(layer_dir, pair, seed: int) -> Path:
    a, b = pair_key(*pair)
    return Path(layer_dir) / "rows" / f"excl{a}-{b}_seed{int(seed)}.json"


def check_pair_row(path: Path, layer: int, pair, seed: int) -> tuple[bool, str]:
    try:
        row = json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        return False, f"unreadable ({type(e).__name__})"
    if not isinstance(row, dict) or (row.get("layer"), row.get("excluded_tasks"), row.get("seed")) != \
            (int(layer), list(pair_key(*pair)), int(seed)):
        return False, "layer/pair/seed do not match the file name"
    if row.get("completed") is not True:
        return False, "not marked completed"
    if not ds.scores_path(Path(path)).exists():
        return False, "its scores file is missing"
    return True, ""


def _inner_doc(cfg: L.LotoConfig, layer: int, data: L.LotoData, probe_overrides) -> dict:
    probe = L.make_probe(probe_overrides)
    eps = data.episodes
    return {"experiment": EXPERIMENT, "stage": "inner", "layer": int(layer), "layer_name": data.names[int(layer)],
            "pool": cfg.pool, "cache": data.identity(), "tasks": list(data.tasks),
            "pairs": [list(p) for p in itertools.combinations(data.tasks, 2)],
            "test_trajectory_ids": {str(t): eps[eps.task_id == t].trajectory_id.tolist() for t in data.tasks},
            "inner_folds": "outer fold k, inner held-out j: train on the seen tasks other than k and j (5 tasks), "
                           "score j; the model of the pair {k, j} (trained once per seed) serves (k, j) and (j, k)",
            "splits_read": list(ds.ALLOWED_SPLITS), "train_horizon": L.TRAIN_HORIZON,
            "eval_horizon": "min(length, task_min_step)", "evaluator": "b4 (failure_prob.engine.episode_metrics)",
            "normalization": "per inner fold: per-dimension mean / population std over every step row (full length) "
                             "of the 5 inner training tasks' train+seen_val episodes, applied as "
                             "(x - mean) / max(std, 1e-6); cache norm_stats/ never read",
            "early_stopping_holdout": "15% of the 5 inner training tasks' episodes, stratified by task x outcome, "
                                      "drawn with the seed (B6)",
            "probe": probe.name, "probe_settings": probe.settings(), "temporary": bool(probe.temporary)}


def run_inner_layer(cfg: L.LotoConfig, layer: int, out_root: Path, loader: Path = ds.DEFAULT_LOADER,
                    overwrite: bool = False, log=print, on_progress=None, probe_overrides: dict | None = None) -> list:
    """Every pair model of one candidate layer for cfg.seeds, then its inner_auc.csv. Completed pair rows are reused.
    probe_overrides are for tests only (TEMPORARY)."""
    layer, out_root = int(layer), Path(out_root)
    data = L.LotoData(cfg.cache_dir, loader, cfg.pool, log=log, on_progress=on_progress)
    if not 0 <= layer < len(data.names):
        raise ValueError(f"layer {layer} not in this cache (0..{len(data.names) - 1})")
    tasks = list(data.tasks)
    pairs = list(itertools.combinations(tasks, 2))
    layer_dir = inner_layer_dir(out_root, layer)
    log(f"EM+L inner L{layer:02d}: tasks {tasks}, {len(pairs)} pair models per seed, seeds {list(cfg.seeds)}")
    doc = _inner_doc(cfg, layer, data, probe_overrides)
    doc["seeds"] = sorted(int(s) for s in cfg.seeds)
    for d in (out_root, out_root / INNER_DIR, layer_dir):
        ds._mkdir_shared(d)
    ds.move_aside_stale_temp_files(layer_dir, log)
    doc = L._check_or_write_config(layer_dir / "config.json", doc)

    todo: dict[tuple, list[int]] = {}
    for pair in pairs:
        for seed in cfg.seeds:
            path = pair_row_path(layer_dir, pair, seed)
            if path.exists():
                ok, reason = check_pair_row(path, layer, pair, int(seed))
                if overwrite:
                    ds._discard(path, "--overwrite given", log)
                elif ok:
                    log(f"inner L{layer:02d} pair {pair} seed {seed}: reusing completed row ({path.name})")
                    continue
                else:
                    ds._discard(path, reason, log)
            todo.setdefault(pair, []).append(int(seed))
    rows = []
    if todo:
        t0 = time.time()
        source = L.LayerSource(data, [layer])
        load_s = time.time() - t0
        log(f"inner L{layer:02d}: features loaded in {load_s:.1f} s; {sum(map(len, todo.values()))} fits to do")
        probe = L.make_probe(probe_overrides)
        settings = doc["probe_settings"]
        eps = data.episodes.set_index("trajectory_id")
        for pair in pairs:
            if pair not in todo:
                continue
            t1 = time.time()
            train_tasks = tuple(t for t in tasks if t not in pair)
            train, tests, stats = task_records(source, train_tasks, pair)
            if _tasks_of(train) != set(train_tasks) or any(_tasks_of(tests[t]) != {t} for t in pair):
                raise RuntimeError(f"inner pair {pair}: records hold the wrong tasks")
            digest, n_stat_rows = L.stats_digest(stats), int(stats[0][2])
            prep_s = time.time() - t1
            for seed in todo[pair]:
                hold = L.holdout_ids(train, seed, settings["es_holdout_fraction"]) \
                    if settings["early_stopping_patience"] else []
                if {int(eps.at[t, "task_id"]) for t in hold} & set(pair):
                    raise RuntimeError("inner early-stopping holdout contains an inner held-out task")
                t2 = time.time()
                fitted = probe.fit(train, seed)
                scores = [x for t in pair for x in fitted.step_scores(tests[t])]   # each task scored on its own
                fit_s = time.time() - t2
                data_in = _eval_input([r for t in pair for r in tests[t]], scores, eps)
                ep_scores = episode_scores(data_in.step_scores, data_in.horizons)
                per_task = {str(t): L._json_safe(L.rank_auc(data_in.labels[data_in.task_ids == t],
                                                             ep_scores[data_in.task_ids == t])) for t in pair}
                path = pair_row_path(layer_dir, pair, seed)
                L.save_scores(ds.scores_path(path), data_in, ep_scores)
                fit_info = dict(fitted.fit_info)
                fit_info.pop("train_loss", None)
                row = {"experiment": EXPERIMENT, "stage": "inner", "layer": layer, "layer_name": doc["layer_name"],
                       "excluded_tasks": list(pair), "seed": int(seed), "train_tasks": list(train_tasks),
                       "TEMPORARY": bool(doc["temporary"]), "n_train_rollouts": len(train),
                       "n_train_steps": int(sum(r["features"].shape[1] for r in train)),
                       "n_holdout_rollouts": len(hold), "holdout_trajectory_ids": hold,
                       "n_test_rollouts": len(data_in.trajectory_ids), "inner_stats_digest": digest,
                       "inner_stats_rows": n_stat_rows, "heldout_roc_auc_by_task": per_task,
                       "fit": json.dumps(fit_info, sort_keys=True, default=str), "load_s": round(load_s, 2),
                       "prep_s": round(prep_s, 2), "fit_s": round(fit_s, 2),
                       "peak_rss_gb": round(ds._peak_rss_gb(), 2), "threads": ds._threads(),
                       "cache_version": doc["cache"]["cache_version"],
                       "cache_manifest_sha256": doc["cache"]["manifest_sha256"], "git_commit": ds._git_commit(),
                       "torch": ds._torch_version(), "scores_file": ds.scores_path(path).name,
                       **ds._job_identity(), "written_utc": ds._utc_now(), "completed": True}
                ds._write_json_atomic(path, row)
                log(f"inner L{layer:02d} pair {pair} seed {seed}: held-out ROC-AUC {per_task} (fit {fit_s:.1f} s, "
                    f"peak RSS {row['peak_rss_gb']} GB)" + ("  [TEMPORARY settings]" if row["TEMPORARY"] else ""))
                rows.append(row)
            del train, tests
    write_inner_auc_csv(layer_dir)
    return rows


def inner_oof(layer_dir: Path, outer: int, seed: int) -> EvalInput | None:
    """Outer fold `outer`'s inner OOF scores of one layer and seed: for each inner held-out task j (the outer fold's
    training tasks), task j's scores from the model trained without {outer, j}. None if a pair is not complete."""
    layer_dir = Path(layer_dir)
    conf = json.loads((layer_dir / "config.json").read_text())
    parts = []
    for j in conf["tasks"]:
        if int(j) == int(outer):
            continue
        path = pair_row_path(layer_dir, (outer, j), seed)
        if not check_pair_row(path, conf["layer"], (outer, j), seed)[0]:
            return None
        part = _select(ds.load_eval_input(ds.scores_path(path)), j)
        if part.trajectory_ids != conf["test_trajectory_ids"][str(j)]:
            raise ValueError(f"{path}: task {j}'s scored episodes differ from the config's")
        parts.append(part)
    return _concat(parts)


def inner_auc_rows(layer_dir: Path, seeds=None) -> list[dict]:
    """Per (outer fold, seed): the inner pooled and task-mean ROC-AUC of this layer (B4 scores), or complete=False."""
    layer_dir = Path(layer_dir)
    conf = json.loads((layer_dir / "config.json").read_text())
    out = []
    for k in conf["tasks"]:
        for seed in (conf["seeds"] if seeds is None else seeds):
            d = inner_oof(layer_dir, k, int(seed))
            row = {"outer_held_out": int(k), "layer": conf["layer"], "layer_name": conf["layer_name"],
                   "seed": int(seed), "inner_tasks": " ".join(str(t) for t in conf["tasks"] if t != k),
                   "TEMPORARY": bool(conf["temporary"]), "complete": d is not None}
            if d is not None:
                s = episode_scores(d.step_scores, d.horizons)
                m = L.oof_metrics(np.asarray(d.labels).astype(int), s, np.asarray(d.task_ids))
                row.update(n_episodes=len(s), n_failures=int(np.sum(d.labels)), inner_roc_auc=m["roc_auc"],
                           inner_roc_auc_taskmean=m["roc_auc_taskmean"])
            out.append(row)
    return out


def write_inner_auc_csv(layer_dir: Path) -> Path:
    import pandas as pd
    path = Path(layer_dir) / "inner_auc.csv"
    tmp = path.with_name(".inner_auc.csv.tmp")
    pd.DataFrame(inner_auc_rows(layer_dir)).to_csv(tmp, index=False)
    tmp.replace(path)
    ds._share(path)
    return path


def inner_fold_direct(source: L.LayerSource, fold: L.Fold, seed: int, probe) -> EvalInput:
    """The unshared reference definition of one outer fold's inner LOTO (one layer, one seed): records are built from
    the fold's 6 training tasks only, so the outer held-out task's features are never even z-scored. The production
    path (pair models) must give exactly these scores (tested)."""
    eps = source.data.episodes.set_index("trajectory_id")
    parts = []
    for j in fold.train_tasks:
        inner_train = tuple(t for t in fold.train_tasks if t != j)
        train, tests, _ = task_records(source, inner_train, (j,))
        if fold.held_out in _tasks_of(train) | _tasks_of(tests[j]):
            raise RuntimeError("the outer held-out task reached an inner fold")
        parts.append(_eval_input(tests[j], probe.fit(train, seed).step_scores(tests[j]), eps))
    return _concat(parts)


# ----------------------------------------------------------------------------------------------- selection
def compute_selection(out_root: Path, seeds, em=EM_LAYERS, late=LATE_LAYERS) -> dict:
    """The chosen layers per outer fold from the inner pair files (the source of truth, not inner_auc.csv). Raises
    Incomplete if any candidate lacks an (outer fold, seed). Writes nothing."""
    seeds = sorted(int(s) for s in seeds)
    em, late = tuple(int(l) for l in em), tuple(int(l) for l in late)
    if not em or not late or set(em) & set(late):
        raise ValueError(f"EM {em} and LATE {late} must be non-empty and disjoint")
    missing, tables, confs = {}, {}, {}
    for l in em + late:
        d = inner_layer_dir(out_root, l)
        if not (d / "config.json").exists():
            missing[l] = ["(not run)"]
            continue
        confs[l] = json.loads((d / "config.json").read_text())
        rows = inner_auc_rows(d, seeds)
        gaps = [f"outer {r['outer_held_out']} seed {r['seed']}" for r in rows if not r["complete"]]
        if gaps:
            missing[l] = gaps
        tables[l] = rows
    if missing:
        raise Incomplete(missing)
    ref = confs[em[0]]
    for l, c in confs.items():
        for key in ("cache", "tasks", "pool", "probe_settings", "test_trajectory_ids"):
            if c[key] != ref[key]:
                raise ValueError(f"inner L{l:02d} differs from L{em[0]:02d} in {key!r}; all candidates must share it")
    folds = []
    for k in ref["tasks"]:
        by_layer = {l: {r["seed"]: r for r in tables[l] if r["outer_held_out"] == k} for l in em + late}
        mean = {l: float(np.mean([by_layer[l][s]["inner_roc_auc"] for s in seeds])) for l in em + late}
        em_star, late_star = choose_layer({l: mean[l] for l in em}), choose_layer({l: mean[l] for l in late})
        folds.append({"held_out": int(k), "train_tasks": [int(t) for t in ref["tasks"] if t != k],
                      "em_layer": em_star, "late_layer": late_star,
                      "em_inner_roc_auc": mean[em_star], "late_inner_roc_auc": mean[late_star],
                      "inner_roc_auc": {f"L{l:02d}": mean[l] for l in em + late},
                      "inner_roc_auc_by_seed": {f"L{l:02d}": {str(s): by_layer[l][s]["inner_roc_auc"] for s in seeds}
                                                for l in em + late},
                      "inner_roc_auc_taskmean": {f"L{l:02d}": float(np.mean([by_layer[l][s]["inner_roc_auc_taskmean"]
                                                                            for s in seeds])) for l in em + late},
                      "n_inner_episodes": int(by_layer[em_star][seeds[0]]["n_episodes"])})
    temporary = any(c["temporary"] for c in confs.values()) or (em, late) != (EM_LAYERS, LATE_LAYERS)
    doc = {"experiment": EXPERIMENT, "stage": "selection", "seeds": seeds, "em_candidates": list(em),
           "late_candidates": list(late), "tie_rule": TIE_RULE, "tie_tolerance": TIE_TOLERANCE,
           "metric": "inner pooled OOF ROC-AUC (B4 episode scores of the 6 inner folds), mean over seeds",
           "cache": ref["cache"], "pool": ref["pool"], "tasks": ref["tasks"], "probe": ref["probe"],
           "probe_settings": ref["probe_settings"], "temporary": bool(temporary), "folds": folds}
    doc["digest"] = _digest(doc)
    return doc


def run_selection(out_root: Path, seeds, em=EM_LAYERS, late=LATE_LAYERS, log=print) -> dict:
    """compute_selection, then selection/selection.json, selection.csv (chosen layers) and inner_table.csv (every
    candidate's inner AUC per outer fold and seed)."""
    import pandas as pd
    doc = compute_selection(out_root, seeds, em, late)
    sel_dir = Path(out_root) / SELECTION_DIR
    ds._mkdir_shared(sel_dir)
    ds._write_json_atomic(sel_dir / SELECTION_FILE, doc)
    pd.DataFrame([{"held_out_task": f["held_out"], "em_layer": f["em_layer"], "em_inner_roc_auc": f["em_inner_roc_auc"],
                   "late_layer": f["late_layer"], "late_inner_roc_auc": f["late_inner_roc_auc"],
                   "n_inner_episodes": f["n_inner_episodes"], "TEMPORARY": doc["temporary"]}
                  for f in doc["folds"]]).to_csv(sel_dir / "selection.csv", index=False)
    long = []
    for f in doc["folds"]:
        for name, mean in f["inner_roc_auc"].items():
            l = int(name[1:])
            long.append({"held_out_task": f["held_out"], "layer": l, "group": "EM" if l in doc["em_candidates"]
                         else "LATE", "inner_roc_auc_mean": mean,
                         "inner_roc_auc_taskmean_mean": f["inner_roc_auc_taskmean"][name],
                         **{f"inner_roc_auc_seed{s}": v for s, v in f["inner_roc_auc_by_seed"][name].items()},
                         "chosen": l in (f["em_layer"], f["late_layer"])})
    pd.DataFrame(long).to_csv(sel_dir / "inner_table.csv", index=False)
    for p in sel_dir.iterdir():
        ds._share(p)
    for f in doc["folds"]:
        log(f"selection: outer fold {f['held_out']}: em* = L{f['em_layer']:02d} ({f['em_inner_roc_auc']:.4f}), "
            f"late* = L{f['late_layer']:02d} ({f['late_inner_roc_auc']:.4f})"
            + ("  [TEMPORARY]" if doc["temporary"] else ""))
    return doc


def load_selection(out_root: Path) -> dict:
    path = Path(out_root) / SELECTION_DIR / SELECTION_FILE
    if not path.exists():
        raise FileNotFoundError(f"no {path}: run the inner jobs and `scripts/loto.py eml-select` first")
    doc = json.loads(path.read_text())
    if _digest({k: v for k, v in doc.items() if k != "digest"}) != doc.get("digest"):
        raise ValueError(f"{path} does not match its digest (edited by hand?)")
    return doc


# ----------------------------------------------------------------------------------------------- combiners
class _LayerCache:
    """Raw layers in memory for the current outer fold; a layer the next fold also uses is kept, others dropped."""

    def __init__(self, data: L.LotoData, log=print):
        self.data, self.log, self.cache = data, log, {}

    def ensure(self, layers) -> float:
        t0 = time.time()
        for l in [l for l in self.cache if l not in layers]:
            del self.cache[l]
        for l in layers:
            if l not in self.cache:
                arrays = self.data.read_layer(l)
                self.cache[l] = (arrays, L.task_sums(self.data.episodes, arrays))
                self.log(f"layer {l} read")
        return time.time() - t0

    def source(self, layers) -> L.LayerSource:
        return L.LayerSource(self.data, list(layers), arrays=[self.cache[l][0] for l in layers],
                             sums=[self.cache[l][1] for l in layers])


def _combiner_doc(cfg: L.LotoConfig, combiner: str, data: L.LotoData, folds, selection: dict, probe_overrides,
                  f3_overrides) -> dict:
    if selection["cache"] != data.identity():
        raise ValueError("the selection was made on a different cache")
    if [f["held_out"] for f in selection["folds"]] != [f.held_out for f in folds]:
        raise ValueError("the selection's outer folds differ from this cache's seen tasks")
    doc = L._base_doc(cfg, combiner, data, folds)
    doc.update(experiment=EXPERIMENT, variant="EM+L (pre-registered second pass)", layer=None,
               selection_digest=selection["digest"], selection_seeds=selection["seeds"],
               em_candidates=selection["em_candidates"], late_candidates=selection["late_candidates"],
               tie_rule=selection["tie_rule"],
               selected_layers={str(f["held_out"]): [f["em_layer"], f["late_layer"]] for f in selection["folds"]})
    if combiner == L.EMLF3:
        if "layers" in (f3_overrides or {}):
            raise ValueError("EMLF3 takes its layers from the selection; do not override them")
        s = {**L.F3_SETTINGS, **(f3_overrides or {}), "layers": "per outer fold: [em*(k), late*(k)]"}
        doc.update(layer_name="EM+L F3: static_weight_fusion on [em*, late*] per fold", f3_settings=s,
                   temporary=bool(f3_overrides) or bool(selection["temporary"]),
                   source="F3 configuration of docs/results/fusion_F1_F2_F3_F6.md row 21, layers from the selection")
    else:
        probe = L.make_probe(probe_overrides)
        doc.update(layer_name="EM+L score: mean of train-z-scored B6 step scores of em*, late*", probe=probe.name,
                   probe_settings=probe.settings(), temporary=bool(probe.temporary) or bool(selection["temporary"]),
                   score_normalization="per fold, seed and layer: (s - mean) / max(std, 1e-6) with the mean and "
                                       "population std of that probe's step scores over every step (full length) of "
                                       "the 6 training tasks' episodes; nothing from the held-out task",
                   combination="mean of the two z-scored step scores; episode score = B4 max over "
                               "[0, min(length, task_min_step))")
    return doc


def score_stats(step_scores) -> tuple[float, float]:
    """Mean and population std over every step of every episode (float64)."""
    x = np.concatenate([np.asarray(s, np.float64).reshape(-1) for s in step_scores])
    return float(x.mean()), float(x.std())


def combine_scores(components) -> list[np.ndarray]:
    """components: [(held-out step scores per episode, mean, std), ...] -> per-step mean of the z-scored scores."""
    n = {len(c[0]) for c in components}
    if len(n) != 1:
        raise ValueError("components score different episodes")
    out = []
    for i in range(n.pop()):
        z = [(np.asarray(s[i], np.float64) - m) / max(sd, SCORE_STD_FLOOR) for s, m, sd in components]
        if len({len(x) for x in z}) != 1:
            raise ValueError(f"episode {i}: components have different lengths")
        out.append(np.mean(z, axis=0))
    return out


def _flat(step_scores) -> tuple[np.ndarray, np.ndarray]:
    lengths = np.array([len(x) for x in step_scores], dtype=np.int64)
    return (np.concatenate([np.asarray(x, np.float32).reshape(-1) for x in step_scores]),
            np.concatenate([[0], np.cumsum(lengths)]))


def component_path(det_dir: Path, task: int, seed: int, layer: int) -> Path:
    return Path(det_dir) / "components" / f"task{int(task)}_seed{int(seed)}_L{int(layer):02d}.npz"


def load_component(path: Path) -> dict:
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    for side in ("train", "heldout"):
        flat, off = d[f"{side}_step_scores"], d[f"{side}_offsets"]
        d[f"{side}_scores"] = [flat[off[i]:off[i + 1]] for i in range(len(off) - 1)]
        d[f"{side}_trajectory_ids"] = [str(t) for t in d[f"{side}_trajectory_ids"]]
    return d


def _base_check(base_out, cfg, data, folds, layer, fold, seed, digest, heldout_scores, probe_overrides) -> dict | None:
    """Does this retrained per-layer probe reproduce the first-pass LOTO detector L{layer} for (fold, seed)? Only
    recorded: the first pass saved no models and no training-episode scores, so its rows cannot replace retraining."""
    if base_out is None:
        return None
    d = Path(base_out) / f"L{int(layer):02d}"
    if not (d / "config.json").exists():
        return {"available": False}
    want = json.loads(json.dumps(L._detector_doc(cfg, f"L{int(layer):02d}", data, folds, probe_overrides, None)))
    have = json.loads((d / "config.json").read_text())
    want_digest = _digest({k: v for k, v in want.items() if k != "seeds"})
    have_digest = _digest({k: v for k, v in have.items() if k != "seeds"})
    out = {"available": True, "config_digest": want_digest, "base_config_digest": have_digest,
           "config_match": want_digest == have_digest}
    path = L.row_path(d, fold.held_out, seed)
    if not L.check_row(path, f"L{int(layer):02d}", fold.held_out, int(seed))[0]:
        return {**out, "row_available": False}
    row = json.loads(path.read_text())
    out.update(row_available=True, fold_stats_digest_match=row.get("fold_stats_digest") == digest)
    if out["config_match"] and out["fold_stats_digest_match"]:
        base = ds.load_eval_input(ds.scores_path(path))
        same_eps = len(base.step_scores) == len(heldout_scores) and \
            all(len(a) == len(b) for a, b in zip(base.step_scores, heldout_scores))
        diff = max(float(np.max(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64))))
                   for a, b in zip(base.step_scores, heldout_scores)) if same_eps else float("nan")
        out.update(max_abs_diff=diff, identical=bool(same_eps and diff == 0.0))
    return out


def _emlf3_fold(cache, fold, layers, seeds, det_dir, doc, f3_overrides, eps, log) -> dict:
    src = cache.source(layers)
    t1 = time.time()
    train, test, stats = src.fold_records(fold, "full")
    L._check_fold_records(fold, train, test)
    prep_s = time.time() - t1
    settings = doc["f3_settings"]
    out = {}
    for seed in seeds:
        hold = L.holdout_ids(train, seed, settings["es_holdout_fraction"]) if settings["early_stopping_patience"] else []
        if {int(eps.at[t, "task_id"]) for t in hold} & {fold.held_out}:
            raise RuntimeError("early-stopping holdout contains the held-out task")
        t2 = time.time()
        run_dir = Path(det_dir) / "fusion_runs" / f"task{fold.held_out}_seed{seed}"
        scores, fr = L.run_f3(train, test, seed, run_dir, {**(f3_overrides or {}), "layers": list(layers)},
                              label=f"LOTO EM+L F3 L{layers[0]}+L{layers[1]} held-out task {fold.held_out}")
        fit_info = {k: fr.get(k) for k in ("chosen_epoch", "epochs_run", "selection", "n_fit_rollouts",
                                           "n_holdout_rollouts", "trainable_parameters", "layer_weights")}
        if fit_info["n_holdout_rollouts"] != len(hold):
            raise RuntimeError("fusion_runner's holdout differs from the fold holdout")
        out[seed] = {"test": test, "scores": scores, "hold": hold, "digest": L.stats_digest(stats),
                     "n_stat_rows": int(stats[0][2]), "n_train": len(train),
                     "n_train_steps": int(sum(r["features"].shape[1] for r in train)), "fit": fit_info,
                     "prep_s": prep_s, "fit_s": time.time() - t2, "extra": {}}
    return out


def _emlscore_component(source: L.LayerSource, fold: L.Fold, seed: int, probe, train=None, test=None) -> dict:
    """One B6 probe of EM+L score: trained on the fold's 6 training tasks; its step scores on every training episode
    (full length) give the z-score statistics; its held-out step scores are what gets combined."""
    if train is None:
        train, test, _ = source.fold_records(fold, "full")
    L._check_fold_records(fold, train, test)
    fitted = probe.fit(train, seed)
    train_scores = [np.asarray(x, np.float32).astype(np.float64) for x in fitted.step_scores(train)]
    heldout = [np.asarray(x, np.float32).astype(np.float64) for x in fitted.step_scores(test)]
    mean, std = score_stats(train_scores)
    fit_info = dict(fitted.fit_info)
    fit_info.pop("train_loss", None)
    return {"train_scores": train_scores, "train_ids": [r["trajectory_ids"][0] for r in train],
            "train_task_ids": [int(r["task_ids"][0]) for r in train], "heldout_scores": heldout,
            "heldout_ids": [r["trajectory_ids"][0] for r in test], "mean": mean, "std": std, "fit": fit_info}


def _emlscore_fold(cache, fold, layers, seeds, det_dir, doc, probe, eps, base_out, cfg, data, folds, probe_overrides,
                   log) -> dict:
    settings = doc["probe_settings"]
    comps: dict[int, dict] = {}
    digests, n_rows, prep_s, test = [], None, 0.0, None
    for layer in layers:
        src = cache.source([layer])
        t1 = time.time()
        train, test_l, stats = src.fold_records(fold, "full")
        L._check_fold_records(fold, train, test_l)
        prep_s += time.time() - t1
        digests.append(L.stats_digest(stats))
        n_rows = int(stats[0][2])
        if test is None:
            test, n_train, n_train_steps = test_l, len(train), int(sum(r["features"].shape[1] for r in train))
        elif [r["trajectory_ids"] for r in test_l] != [r["trajectory_ids"] for r in test]:
            raise RuntimeError("the two layers' held-out episodes differ")
        for seed in seeds:
            hold = L.holdout_ids(train, seed, settings["es_holdout_fraction"]) \
                if settings["early_stopping_patience"] else []
            if {int(eps.at[t, "task_id"]) for t in hold} & {fold.held_out}:
                raise RuntimeError("early-stopping holdout contains the held-out task")
            t2 = time.time()
            c = _emlscore_component(src, fold, seed, probe, train, test_l)
            c.update(hold=hold, fit_s=time.time() - t2, digest=digests[-1],
                     base_check=_base_check(base_out, cfg, data, folds, layer, fold, seed, digests[-1],
                                            c["heldout_scores"], probe_overrides))
            tr_flat, tr_off = _flat(c["train_scores"])
            ho_flat, ho_off = _flat(c["heldout_scores"])
            ds._write_npz_atomic(component_path(det_dir, fold.held_out, seed, layer),
                                 train_step_scores=tr_flat, train_offsets=tr_off,
                                 train_trajectory_ids=np.asarray(c["train_ids"], dtype=str),
                                 train_task_ids=np.asarray(c["train_task_ids"], np.int64),
                                 heldout_step_scores=ho_flat, heldout_offsets=ho_off,
                                 heldout_trajectory_ids=np.asarray(c["heldout_ids"], dtype=str),
                                 score_mean=np.float64(c["mean"]), score_std=np.float64(c["std"]),
                                 layer=np.int64(layer), seed=np.int64(seed), held_out_task=np.int64(fold.held_out))
            comps.setdefault(seed, {})[layer] = c
        del train, test_l
    out = {}
    for seed in seeds:
        cs = [comps[seed][l] for l in layers]
        if cs[0]["hold"] != cs[1]["hold"]:
            raise RuntimeError("the two probes drew different early-stopping holdouts")   # same records, same seed
        scores = combine_scores([(c["heldout_scores"], c["mean"], c["std"]) for c in cs])
        labels = np.array([float(r["labels"].reshape(-1)[0]) for r in test])
        horizons = np.array([min(int(eps.at[t, "length"]), int(eps.at[t, "task_min_step"]))
                             for t in cs[0]["heldout_ids"]], dtype=np.int64)
        components = {}
        for l, c in zip(layers, cs):
            auc = _ranking_metrics(labels.astype(int), episode_scores(c["heldout_scores"], horizons))[0]
            components[f"L{l:02d}"] = {"score_mean": c["mean"], "score_std": c["std"], "fold_stats_digest": c["digest"],
                                       "heldout_roc_auc": L._json_safe(auc), "fit": c["fit"],
                                       "fit_s": round(c["fit_s"], 2), "base_check": c["base_check"],
                                       "file": component_path(det_dir, fold.held_out, seed, l).name}
        out[seed] = {"test": test, "scores": scores, "hold": cs[0]["hold"],
                     "digest": hashlib.sha256("".join(digests).encode()).hexdigest()[:16], "n_stat_rows": n_rows,
                     "n_train": n_train, "n_train_steps": n_train_steps,
                     "fit": {f"L{l:02d}": c["fit"] for l, c in zip(layers, cs)}, "prep_s": prep_s,
                     "fit_s": sum(c["fit_s"] for c in cs),
                     "extra": {"components": json.dumps(components, sort_keys=True, default=str)}}
    return out


def run_combiner(cfg: L.LotoConfig, combiner: str, out_root: Path, loader: Path = ds.DEFAULT_LOADER,
                 overwrite: bool = False, log=print, on_progress=None, probe_overrides: dict | None = None,
                 f3_overrides: dict | None = None, base_out: Path | None = None) -> list[dict]:
    """All 7 outer folds x cfg.seeds of EMLF3 or EMLscore with the layers of <out>/selection/selection.json. Rows in
    the loto.run_detector format; completed rows are reused. base_out (the first-pass LOTO folder, optional) is only
    read to record whether EMLscore's retrained per-layer probes reproduce the first-pass L{l} detectors."""
    combiner = L.parse_detector(combiner)
    if combiner not in COMBINERS:
        raise ValueError(f"combiner must be one of {COMBINERS}, got {combiner!r}")
    out_root = Path(out_root)
    det_dir = out_root / combiner
    data = L.LotoData(cfg.cache_dir, loader, cfg.pool, log=log, on_progress=on_progress)
    folds = L.make_folds(data.tasks)
    selection = load_selection(out_root)
    doc = _combiner_doc(cfg, combiner, data, folds, selection, probe_overrides, f3_overrides)
    doc["seeds"] = sorted(int(s) for s in cfg.seeds)
    log(f"EM+L {combiner}: {len(data.episodes)} seen episodes, {len(folds)} folds, seeds {list(cfg.seeds)}, "
        f"layers per fold {doc['selected_layers']}")
    ds._mkdir_shared(out_root)
    ds._mkdir_shared(det_dir)
    ds.move_aside_stale_temp_files(det_dir, log)
    doc = L._check_or_write_config(det_dir / "config.json", doc)

    todo: dict[int, list[int]] = {}
    for f in folds:
        for seed in cfg.seeds:
            path = L.row_path(det_dir, f.held_out, seed)
            if path.exists():
                ok, reason = L.check_row(path, combiner, f.held_out, int(seed))
                if overwrite:
                    ds._discard(path, "--overwrite given", log)
                elif ok:
                    log(f"{combiner} task {f.held_out} seed {seed}: reusing completed row ({path})")
                    continue
                else:
                    ds._discard(path, reason, log)
            todo.setdefault(f.held_out, []).append(int(seed))
    if not todo:
        log(f"{combiner}: every fold and seed reused; nothing to compute")
        L.write_rows_csv(det_dir)
        return []
    cache = _LayerCache(data, log)
    probe = L.make_probe(probe_overrides) if combiner == L.EMLSCORE else None
    eps = data.episodes.set_index("trajectory_id")
    by_fold = {f["held_out"]: f for f in selection["folds"]}
    rows = []
    for f in folds:
        if f.held_out not in todo:
            continue
        sel = by_fold[f.held_out]
        layers = [int(sel["em_layer"]), int(sel["late_layer"])]
        load_s = cache.ensure(layers)
        if combiner == L.EMLF3:
            results = _emlf3_fold(cache, f, layers, todo[f.held_out], det_dir, doc, f3_overrides, eps, log)
        else:
            results = _emlscore_fold(cache, f, layers, todo[f.held_out], det_dir, doc, probe, eps, base_out, cfg,
                                     data, folds, probe_overrides, log)
        inner = {k: sel[k] for k in ("em_layer", "late_layer", "em_inner_roc_auc", "late_inner_roc_auc",
                                     "inner_roc_auc", "inner_roc_auc_by_seed", "n_inner_episodes")}
        for seed, res in results.items():
            test = res["test"]
            data_in = _eval_input(test, res["scores"], eps)          # float32 as saved, back to float64
            ep_scores = episode_scores(data_in.step_scores, data_in.horizons)
            labels = np.asarray(data_in.labels)
            roc, pr, tpr = _ranking_metrics(labels.astype(int), ep_scores)
            path = L.row_path(det_dir, f.held_out, seed)
            L.save_scores(ds.scores_path(path), data_in, ep_scores)
            row = {"experiment": EXPERIMENT, "detector": combiner, "layer": None, "layer_name": doc["layer_name"],
                   "em_layer": layers[0], "late_layer": layers[1], "layers": layers,
                   "held_out_task": f.held_out, "seed": int(seed), "train_tasks": list(f.train_tasks),
                   "TEMPORARY": bool(doc["temporary"]), "n_train_rollouts": res["n_train"],
                   "n_train_steps": res["n_train_steps"], "n_holdout_rollouts": len(res["hold"]),
                   "holdout_trajectory_ids": res["hold"], "n_test_rollouts": len(test),
                   "n_test_failures": int(labels.sum()), "fold_stats_digest": res["digest"],
                   "fold_stats_rows": res["n_stat_rows"], "heldout_roc_auc": L._json_safe(roc),
                   "heldout_pr_auc": L._json_safe(pr), "heldout_tpr_at_5_fpr": L._json_safe(tpr),
                   "inner_selection": json.dumps(inner, sort_keys=True), "selection_digest": selection["digest"],
                   "fit": json.dumps(res["fit"], sort_keys=True, default=str), **res["extra"],
                   "load_s": round(load_s, 2), "prep_s": round(res["prep_s"], 2), "fit_s": round(res["fit_s"], 2),
                   "peak_rss_gb": round(ds._peak_rss_gb(), 2), "threads": ds._threads(),
                   "cache_version": doc["cache"]["cache_version"],
                   "cache_manifest_sha256": doc["cache"]["manifest_sha256"], "git_commit": ds._git_commit(),
                   "torch": ds._torch_version(), "scores_file": ds.scores_path(path).name,
                   **ds._job_identity(), "written_utc": ds._utc_now(), "completed": True}
            ds._write_json_atomic(path, row)
            shown = "n/a (one outcome)" if math.isnan(roc) else f"{roc:.3f}"
            log(f"{combiner} task {f.held_out} seed {seed} (L{layers[0]:02d} + L{layers[1]:02d}): held-out ROC-AUC "
                f"{shown} (fit {res['fit_s']:.1f} s, peak RSS {row['peak_rss_gb']} GB)"
                + ("  [TEMPORARY settings]" if row["TEMPORARY"] else ""))
            rows.append(row)
        del results
    L.write_rows_csv(det_dir)
    return rows
