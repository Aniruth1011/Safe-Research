"""N3: the single, locked, final evaluation on the UNSEEN LIBERO-10 tasks (docs/n3_preregistration.md, the spec).

N3 is one more "fold" of the LOTO runner (failure_prob/engine/loto.py): train every detector on the seen tasks, test it
on a test set.

    --test unseen --allow-unseen   train on all 7 seen tasks (train + seen_val, 350 episodes), test on unseen_test
                                   (tasks 0, 3, 5, 150 episodes). Needs N3_CONFIRM=<full sha256 of the pre-reg>.
    --test dry-run --heldout-task T  T a seen task: train on the other 6 seen tasks (300 episodes), test on task T
                                   (50 episodes). The whole pipeline, statistics and outputs; unseen_test is never read.
                                   B6 / avg / F3 / EM+L detectors with seed s equal the LOTO fold-T rows exactly.

Detectors (pre-registration section 3; ids used in every output):
    A1 L32-B6 (comparator), F-L L31-B6, F-M L12-B6, F-A avg-B6, F-3 F3 (L3+L21+L31),
    EMLF3 / EMLscore (F-EM: em* in 1-20 and late* in 27-33 chosen by an inner LOTO over the training tasks),
    D1 SAFE MLP raw, D2 SAFE MLP normalized, D4 SAFE cosine k-NN (failure_prob/engine/safe_adapter.py).
    D3 (SAFE LSTM) was dropped from the pre-registration before sign-off (compute time): it is not an N3 detector and
    every N3 run mode refuses it (the adapter keeps the LSTM for scripts/n3.py safe-check only).
Every detector: z-score statistics from the training episodes only (loto.fold_stats, never the cache's norm_stats), B4
scoring (max step score over [0, min(length, task_min_step))), seeds 0, 1, 2.

Jobs ("groups", one Slurm array task each; scripts/carc/n3.slurm):
    eml [EMLF3, EMLscore] | safe [D1, D2, D4] | layers [A1, F-L, F-M] | avg [F-A] | F3 [F-3]
then `aggregate` (statistics), which reads only the per-detector score files, never the cache.

Unseen guard: unseen mode refuses before any file is opened unless allow_unseen is given; then it refuses unless
N3_CONFIRM equals the full sha256 of docs/n3_preregistration.md, the pre-registration is no longer a DRAFT, and
its `EM+L status: INCLUDED|DROPPED` line agrees with --no-eml (DROPPED requires it, INCLUDED refuses it). The unseen features are read only through the loader's allow_unseen path
(collection/load_cache.SharedCache.records(..., allow_unseen=True)), each needed layer exactly once per job
(UnseenFeatures). Dry-run mode reads through loto.LotoData (depth_sweep.SeenOnlyCache), which cannot open unseen_test.

Locking (<out>/): run_config.json (first attempt), attempts.jsonl (every job start: time, commit, config digest,
reason, submission), RUNNING, COMPLETE (written by aggregate after every score file and table exists, with their
sha256). COMPLETE present -> nothing starts. A job whose commit or config digest differs from the first attempt is
refused; in unseen mode a dirty working tree is refused and a new submission (resubmit) needs a reason.
Provenance in every output: git commit, config digest, pre-reg sha256, cache manifest sha256, seeds, detectors,
allow_unseen. No host names, no job ids.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from failure_prob.engine import depth_sweep as ds
from failure_prob.engine import loto as L
from failure_prob.engine import loto_emL as E
from failure_prob.engine import safe_adapter as SA
from failure_prob.engine.episode_metrics import _ranking_metrics, episode_scores
from failure_prob.engine.sweep_plugins import EvalInput
from failure_prob.protocol import TRAIN_SEEDS, UNSEEN_TASKS

EXPERIMENT = "N3_unseen_final"
PREREG_PATH = ds.REPO_ROOT / "docs" / "n3_preregistration.md"
MODES = ("dry-run", "unseen")
TEST_SPLIT = "unseen_test"

# ----------------------------------------------------------------------------------------------- detectors
LAYER_DETECTORS = {"A1": 32, "F-L": 31, "F-M": 12}
LOTO_NAME = {"A1": "L32", "F-L": "L31", "F-M": "L12", "F-A": L.AVG, "F-3": L.F3, "EMLF3": L.EMLF3,
             "EMLscore": L.EMLSCORE}
ROLES = {"A1": "comparator for all tests (L32-B6)", "F-L": "finalist, co-primary test 1 (L31-B6)",
         "F-M": "finalist, co-primary test 2 (L12-B6)", "F-A": "finalist, secondary (all-layer average avg-B6)",
         "F-3": "finalist, secondary (F3 static-weight fusion L3+L21+L31)",
         "EMLF3": "F-EM via F3 on [em*, late*], secondary (task-mean)",
         "EMLscore": "F-EM via mean of train-z-scored B6 scores of em*, late*, secondary (task-mean and pooled)",
         "D1": "SAFE MLP raw (C1 winner), descriptive + Holm contrasts vs F-L and A1",
         "D2": "SAFE MLP normalized (C1-norm winner), descriptive",
         "D4": "SAFE cosine k-NN (C3 winner), descriptive"}
BASE_DETECTORS = ("A1", "F-L", "F-M", "F-A", "F-3")
EML_DETECTORS = (L.EMLF3, L.EMLSCORE)
SAFE_DETECTORS = ("D1", "D2", "D4")
DROPPED = {"D3": "SAFE LSTM (C2)", "safe_lstm": "the SAFE LSTM job (D3)"}   # dropped before sign-off (compute time)
GROUPS = {"eml": EML_DETECTORS, "safe": ("D1", "D2", "D4"), "layers": ("A1", "F-L", "F-M"),
          "avg": ("F-A",), "F3": ("F-3",)}
GROUP_ORDER = tuple(GROUPS)            # Slurm array index -> group (longest jobs first)
GROUP_THREADS = {"eml": 4, "safe": 8, "layers": 4, "avg": 4, "F3": 4}  # B6 groups = LOTO's 4

# ----------------------------------------------------------------------------------------------- statistics
STRATA = "task_outcome"
METRICS = L.METRICS                    # roc_auc, pr_auc, tpr_at_5_fpr, roc_auc_taskmean
PRIMARY = (("test 1", "F-L", "A1", "roc_auc"), ("test 2", "F-M", "A1", "roc_auc_taskmean"))
PRIMARY_ALPHA, PRIMARY_CI = 0.025, 0.975
SECONDARY = (("F-M", "A1", "roc_auc"), ("F-A", "A1", "roc_auc"), ("F-3", "A1", "roc_auc"), ("F-L", "F-3", "roc_auc"),
             ("F-L", "D1", "roc_auc"), ("A1", "D1", "roc_auc"),
             (L.EMLF3, "A1", "roc_auc_taskmean"), (L.EMLSCORE, "A1", "roc_auc_taskmean"),
             (L.EMLSCORE, "A1", "roc_auc"))   # pooled EMLscore test added 2026-11-30 (pre-reg section 6)
SECONDARY_ALPHA, SECONDARY_CI, DESCRIPTIVE_CI = 0.05, 0.95, 0.95

RUN_CONFIG, ATTEMPTS, RUNNING, COMPLETE = "run_config.json", "attempts.jsonl", "RUNNING", "COMPLETE"


class GuardError(PermissionError):
    """The unseen guard or the lock refused to start."""


class Incomplete(RuntimeError):
    def __init__(self, missing):
        self.missing = missing
        super().__init__(f"incomplete groups / detectors: {missing}")


# ----------------------------------------------------------------------------------------------- config
@dataclass
class N3Config:
    cache_dir: str | None
    test: str                                   # "dry-run" or "unseen"
    heldout_task: int | None = None             # dry-run only: the seen task standing in for unseen_test
    allow_unseen: bool = False
    pool: str = "mean"
    seeds: tuple = tuple(TRAIN_SEEDS)
    eml: bool = True                            # F-EM (EMLF3 + EMLscore): in N3 by default (planned contrast)
    bootstrap: int = 10000
    bootstrap_seed: int = 0
    # TESTS ONLY: anything below set makes the run TEMPORARY (recorded everywhere)
    probe_overrides: dict | None = None
    f3_overrides: dict | None = None
    safe_overrides: dict | None = None          # {"D1": {"n_epochs": 3}, ...}
    layer_overrides: dict | None = None         # e.g. {"A1": 3, "F-L": 2, "F-M": 1} on a 5-layer synthetic cache
    safe_layer: int | None = None
    em_layers: tuple = E.EM_LAYERS
    late_layers: tuple = E.LATE_LAYERS

    def __post_init__(self):
        if self.test not in MODES:
            raise ValueError(f"--test must be one of {MODES}, got {self.test!r}")
        if self.test == "dry-run":
            if self.heldout_task is None:
                raise ValueError("--test dry-run needs --heldout-task T (a seen task)")
            if int(self.heldout_task) in UNSEEN_TASKS:
                raise ValueError(f"--heldout-task {self.heldout_task} is an unseen task; dry-run uses a seen task")
            if self.allow_unseen:
                raise ValueError("--allow-unseen belongs to --test unseen only")
            self.heldout_task = int(self.heldout_task)
        elif self.heldout_task is not None:
            raise ValueError("--heldout-task belongs to --test dry-run only")
        self.seeds = tuple(sorted(int(s) for s in self.seeds))
        self.em_layers, self.late_layers = tuple(self.em_layers), tuple(self.late_layers)

    @property
    def detectors(self) -> tuple[str, ...]:
        return BASE_DETECTORS + (EML_DETECTORS if self.eml else ()) + SAFE_DETECTORS

    @property
    def groups(self) -> tuple[str, ...]:
        return tuple(g for g in GROUP_ORDER if set(GROUPS[g]) & set(self.detectors))

    def safe_args(self, det: str) -> dict | None:
        return (self.safe_overrides or {}).get(det)

    def layer_of(self, det: str) -> int:
        return int((self.layer_overrides or {}).get(det, LAYER_DETECTORS[det]))

    @property
    def l32(self) -> int:
        return int(self.safe_layer if self.safe_layer is not None else SA.SAFE_LAYER)

    @property
    def temporary(self) -> bool:
        return bool(self.probe_overrides or self.f3_overrides or self.safe_overrides or self.layer_overrides
                    or self.safe_layer is not None or (self.em_layers, self.late_layers) != (E.EM_LAYERS,
                                                                                         E.LATE_LAYERS))

    @property
    def test_tasks(self) -> list[int]:
        return [self.heldout_task] if self.test == "dry-run" else sorted(UNSEEN_TASKS)


def prereg_sha256(path: Path | None = None) -> str:
    return hashlib.sha256(Path(path or PREREG_PATH).read_bytes()).hexdigest()


def detector_settings(cfg: N3Config, det: str) -> dict:
    probe = L.make_probe(cfg.probe_overrides)
    if det in LAYER_DETECTORS:
        return {"kind": "B6 single layer", "layer": cfg.layer_of(det), "probe": probe.name,
                "probe_settings": probe.settings()}
    if det == "F-A":
        return {"kind": "B6 on the all-layer average", "avg_definition": "mean over layers 1-31 and 33 (all but the "
                "embeddings and the final post-norm layer) of the training-z-scored layers (depth sweep S5, LOTO avg)",
                "probe": probe.name, "probe_settings": probe.settings()}
    if det == "F-3":
        return {"kind": "F3 static-weight fusion (fusion_runner)", "f3_settings": {**L.F3_SETTINGS,
                                                                                 **(cfg.f3_overrides or {})},
                "source": "docs/results/fusion_F1_F2_F3_F6.md row 21"}
    if det in EML_DETECTORS:
        doc = {"kind": "EM+L", "em_candidates": list(cfg.em_layers), "late_candidates": list(cfg.late_layers),
               "tie_rule": E.TIE_RULE, "selection": "inner LOTO over the training tasks (B6 probe, B4, pooled inner "
               "OOF ROC-AUC, mean over seeds), then frozen"}
        if det == L.EMLF3:
            doc["f3_settings"] = {**L.F3_SETTINGS, **(cfg.f3_overrides or {}), "layers": "[em*, late*]"}
        else:
            doc.update(probe=probe.name, probe_settings=probe.settings(),
                       combination="mean of the two probes' step scores, each z-scored with the mean / population std "
                                   "of its step scores over every step of the training episodes; B4 max")
        return doc
    if det in SAFE_DETECTORS:
        return {"kind": "SAFE baseline (in-process adapter)", **SA.settings(det, cfg.safe_args(det)),
                "layer": cfg.l32, "eval_rng_splits": SA.EVAL_SPLITS}
    raise ValueError(f"unknown detector {det!r}")


def run_doc(cfg: N3Config) -> dict:
    """Everything that defines the run (the config digest covers it). No paths, no cache identity (recorded beside)."""
    return {"experiment": EXPERIMENT, "test": cfg.test, "heldout_task": cfg.heldout_task,
            "test_split": TEST_SPLIT if cfg.test == "unseen" else f"seen task {cfg.heldout_task} (dry-run)",
            "test_tasks": cfg.test_tasks,
            "train": ("all train + seen_val episodes of the seen tasks" if cfg.test == "unseen" else
                      f"all train + seen_val episodes of the seen tasks except {cfg.heldout_task}"),
            "pool": cfg.pool, "seeds": list(cfg.seeds), "detectors": list(cfg.detectors), "eml_included": cfg.eml,
            "settings": {d: detector_settings(cfg, d) for d in cfg.detectors},
            "normalization": "per-dimension mean / population std over every step row (full length) of the training "
                             "episodes (loto.fold_stats), applied as (x - mean) / max(std, 1e-6); norm_stats/ never read",
            "evaluator": "b4: episode score = max step score over [0, min(length, task_min_step))",
            "statistics": {"bootstrap_resamples": cfg.bootstrap, "bootstrap_seed": cfg.bootstrap_seed,
                           "strata": "task x outcome", "seed_average": "metric averaged over the seeds inside each "
                           "resample", "intervals": "percentile", "p_value": "two-sided, 2 x smaller tail share",
                           "primary": [list(p) for p in PRIMARY], "primary_alpha": PRIMARY_ALPHA,
                           "primary_ci": PRIMARY_CI, "secondary_holm": [list(s) for s in _secondary(cfg)],
                           "secondary_alpha": SECONDARY_ALPHA, "secondary_ci": SECONDARY_CI},
            "prereg_sha256": prereg_sha256(), "temporary": cfg.temporary}


def config_digest(cfg: N3Config) -> str:
    return hashlib.sha256(json.dumps(run_doc(cfg), sort_keys=True, default=str).encode()).hexdigest()[:16]


def _secondary(cfg: N3Config):
    return tuple(s for s in SECONDARY if s[0] in cfg.detectors and s[1] in cfg.detectors)


# ----------------------------------------------------------------------------------------------- unseen guard
EML_STATUS_RE = re.compile(r"^\s*`?EM\+L status:\s*([^`\s]*)\s*`?\s*$", re.MULTILINE)


def prereg_eml_status(path: Path | None = None) -> str:
    """The pre-registration's machine-readable `EM+L status: INCLUDED|DROPPED` line (section 4), set at sign-off.
    Raises GuardError when the line is missing, repeated or has any other value."""
    found = EML_STATUS_RE.findall(Path(path or PREREG_PATH).read_text())
    if len(found) != 1 or found[0] not in ("INCLUDED", "DROPPED"):
        raise GuardError("docs/n3_preregistration.md needs exactly one line `EM+L status: INCLUDED` or "
                         f"`EM+L status: DROPPED` (found {found or 'none'}); refusing the unseen run")
    return found[0]


def check_unseen_unlock(allow_unseen: bool, confirm: str | None, prereg: Path | None = None,
                        eml: bool | None = None) -> str:
    """Raise GuardError unless the unseen run is explicitly unlocked. Opens no file before the flag check, and only the
    pre-registration (a repo file) after it. Checks, in order: --allow-unseen; N3_CONFIRM equals the FULL sha256 of
    the on-disk pre-registration (64 hex digits, any case); the pre-registration is not a DRAFT; and, when `eml` is
    given, that it agrees with the pre-registration's `EM+L status` (INCLUDED -> eml must be on, DROPPED -> off).
    Returns the pre-registration sha256."""
    if not allow_unseen:
        raise GuardError("--test unseen reads unseen_test (the locked final benchmark); refusing without "
                         "--allow-unseen")
    if not confirm:
        raise GuardError("--allow-unseen also needs N3_CONFIRM=<the full sha256 of docs/n3_preregistration.md, as "
                         "recorded at sign-off>")
    path = Path(prereg or PREREG_PATH)
    sha = prereg_sha256(path)
    if str(confirm).strip().lower() != sha:
        raise GuardError("N3_CONFIRM does not match the pre-registration's sha256 (it must be the full 64-hex-digit "
                         "`sha256sum docs/n3_preregistration.md` recorded at sign-off)")
    head = "\n".join(path.read_text().splitlines()[:6])
    if "Status: DRAFT" in head or "Not signed off" in head:
        raise GuardError("docs/n3_preregistration.md is still a DRAFT (not signed off); the unseen run needs the "
                         "signed-off pre-registration committed in this checkout")
    if eml is not None:
        status = prereg_eml_status(path)
        if status == "INCLUDED" and not eml:
            raise GuardError("the pre-registration says `EM+L status: INCLUDED`; refusing --no-eml")
        if status == "DROPPED" and eml:
            raise GuardError("the pre-registration says `EM+L status: DROPPED`; the unseen run needs --no-eml")
    return sha


class UnseenFeatures:
    """The unseen_test episodes and their raw features, read ONLY through the loader's allow_unseen path, each layer at
    most once per process (a second request raises). Construct only after check_unseen_unlock."""

    def __init__(self, cache_dir, loader: Path = ds.DEFAULT_LOADER, pool: str = "mean", log=print, on_progress=None,
                 unlocked: bool = False):
        if not unlocked:
            raise GuardError("UnseenFeatures needs a passed check_unseen_unlock (unlocked=True)")
        mod = ds.load_cache_module(loader)
        self._cache = mod.SharedCache(Path(cache_dir), reader=lambda p: ds.read_npy_sequential(
            p, log=log, on_progress=on_progress))
        self.pool, self.loaded = pool, {}
        eps = self._cache.episodes
        self.episodes = eps[eps.split == TEST_SPLIT].reset_index(drop=True)
        tasks = sorted(int(t) for t in self.episodes.task_id.unique())
        if tasks != sorted(UNSEEN_TASKS):
            raise ValueError(f"unseen_test holds tasks {tasks}, the protocol's unseen tasks are {sorted(UNSEEN_TASKS)}")
        for t, g in self.episodes.groupby("task_id"):
            if set(g.task_min_step) != {int(g.length.min())}:      # SAFE: minimum length over the task's rollouts
                raise ValueError(f"unseen task {t}: task_min_step {sorted(set(g.task_min_step))} is not the minimum "
                                 f"episode length {int(g.length.min())}")

    def raw(self, layer: int) -> list[np.ndarray]:
        """Per unseen episode (episodes.csv order) its raw float32 [T, D] features of `layer` (float16 values)."""
        layer = int(layer)
        if layer in self.loaded:
            raise RuntimeError(f"unseen layer {layer} requested twice in one job (it is read exactly once)")
        recs = self._cache.records(TEST_SPLIT, [layer], pool=self.pool, normalize=False, horizon="full",
                                   allow_unseen=True)
        self._cache._mm.pop((self.pool, TEST_SPLIT, layer), None)  # the records hold their own copies
        if [r["trajectory_ids"][0] for r in recs] != self.episodes.trajectory_id.tolist():
            raise RuntimeError("unseen records are not in episodes.csv order")
        self.loaded[layer] = 1
        return [r["features"][0, :, 0, :].numpy() for r in recs]


# ----------------------------------------------------------------------------------------------- git / provenance
def _git_state() -> tuple[str, bool]:
    try:
        sha = subprocess.run(["git", "-C", str(ds.REPO_ROOT), "rev-parse", "HEAD"], capture_output=True,
                             text=True).stdout.strip() or "unknown"
        dirty = bool(subprocess.run(["git", "-C", str(ds.REPO_ROOT), "status", "--porcelain", "--untracked-files=no"],
                                    capture_output=True, text=True).stdout.strip())
        return sha, dirty
    except OSError:
        return "unknown", True


def provenance(cfg: N3Config, cache_sha: str | None) -> dict:
    commit, dirty = _git_state()
    return {"experiment": EXPERIMENT, "git_commit": commit, "git_dirty": dirty, "config_digest": config_digest(cfg),
            "prereg_sha256": prereg_sha256(), "cache_manifest_sha256": cache_sha, "seeds": list(cfg.seeds),
            "detectors": list(cfg.detectors), "allow_unseen": bool(cfg.allow_unseen), "test": cfg.test,
            "heldout_task": cfg.heldout_task, "temporary": cfg.temporary}


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ----------------------------------------------------------------------------------------------- locking
def _read_attempts(out: Path) -> list[dict]:
    p = Path(out) / ATTEMPTS
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def begin(out: Path, cfg: N3Config, group: str, cache_sha: str | None, reason: str = "",
          submission: str = "", log=print) -> dict:
    """Lock checks + attempts log + RUNNING. Raises GuardError when the run must not start."""
    out = Path(out)
    if (out / COMPLETE).exists():
        raise GuardError(f"{out / COMPLETE} exists: this N3 run is finished; nothing may start in this folder")
    commit, dirty = _git_state()
    digest = config_digest(cfg)
    if cfg.test == "unseen" and (dirty or commit == "unknown"):
        raise GuardError("the unseen run needs a clean, committed checkout (tracked files have uncommitted changes)")
    attempts = _read_attempts(out)
    if attempts:
        first = attempts[0]
        if first["git_commit"] != commit or first["config_digest"] != digest:
            raise GuardError(f"this folder's first attempt ran commit {first['git_commit'][:12]} with config "
                             f"{first['config_digest']}; this job has commit {commit[:12]} / config {digest}. Only an "
                             "unchanged resubmit (same commit, same config) is allowed")
        known = {a.get("cache_manifest_sha256") for a in attempts} - {None}
        if cache_sha is not None and known and cache_sha not in known:
            raise GuardError("the cache manifest differs from the first attempt's")
        if cfg.test == "unseen" and submission not in {a.get("submission") for a in attempts} and not reason:
            raise GuardError("resubmitting an unseen run needs a reason (N3_REASON / --reason), logged in "
                             f"{ATTEMPTS}")
    ds._mkdir_shared(out)
    rc = out / RUN_CONFIG
    if not rc.exists():
        ds._write_json_atomic(rc, {"run": run_doc(cfg), "provenance": provenance(cfg, cache_sha)})
    elif json.loads(rc.read_text())["provenance"]["config_digest"] != digest:
        raise GuardError(f"{rc} holds a different configuration")
    entry = {"time_utc": ds._utc_now(), "git_commit": commit, "git_dirty": dirty, "config_digest": digest,
             "prereg_sha256": prereg_sha256(), "cache_manifest_sha256": cache_sha, "group": group,
             "submission": submission or "", "reason": reason or ("first attempt" if not attempts else ""),
             "test": cfg.test, "allow_unseen": bool(cfg.allow_unseen)}
    fd = os.open(out / ATTEMPTS, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, (json.dumps(entry, sort_keys=True) + "\n").encode())
        os.fsync(fd)
    finally:
        os.close(fd)
    ds._write_json_atomic(out / RUNNING, entry)
    log(f"N3 {group}: attempt logged (commit {commit[:12]}, config {digest}, reason {entry['reason']!r})")
    return entry


# ----------------------------------------------------------------------------------------------- data
class N3Data:
    """Training data (seen tasks, via loto.LotoData: train + seen_val only) and the test episodes (dry-run: the held-out
    seen task's episodes from the same arrays; unseen: UnseenFeatures)."""

    def __init__(self, cfg: N3Config, loader: Path = ds.DEFAULT_LOADER, log=print, on_progress=None,
                 unseen: UnseenFeatures | None = None):
        self.cfg, self.log = cfg, log
        self.seen = L.LotoData(cfg.cache_dir, loader, cfg.pool, log=log, on_progress=on_progress)
        tasks = self.seen.tasks
        if cfg.test == "dry-run":
            if cfg.heldout_task not in tasks:
                raise ValueError(f"--heldout-task {cfg.heldout_task} is not a seen task of this cache ({tasks})")
            self.fold = L.Fold(cfg.heldout_task, tuple(t for t in tasks if t != cfg.heldout_task))
            eps = self.seen.episodes
            self.test_episodes = eps[eps.task_id == cfg.heldout_task].reset_index(drop=True)
            if unseen is not None:
                raise ValueError("dry-run never reads unseen_test")
        else:
            if unseen is None:
                raise GuardError("unseen mode needs UnseenFeatures (after check_unseen_unlock)")
            self.fold = L.Fold(-1, tuple(tasks))           # held_out -1: every seen episode is a training episode
            self.test_episodes = unseen.episodes
        self.unseen = unseen
        self.train_tasks = self.fold.train_tasks
        self.names = self.seen.names
        eps = self.seen.episodes
        self.train_episodes = eps[eps.task_id.isin(self.train_tasks)]

    def identity(self) -> dict:
        return self.seen.identity()

    # -- records -------------------------------------------------------------------------------------------------
    def check_train(self, train) -> None:
        tasks = {int(r["task_ids"][0]) for r in train}
        if tasks != set(self.train_tasks) or len(train) != len(self.train_episodes):
            raise RuntimeError(f"training records hold tasks {sorted(tasks)} / {len(train)} episodes; expected "
                               f"{list(self.train_tasks)} / {len(self.train_episodes)}")

    def check_test(self, test) -> None:
        if [r["trajectory_ids"][0] for r in test] != self.test_episodes.trajectory_id.tolist():
            raise RuntimeError("test records are not exactly the test episodes")
        if {int(r["task_ids"][0]) for r in test} & set(self.train_tasks):
            raise RuntimeError("a test record belongs to a training task")

    def unseen_test_records(self, raws: list[list[np.ndarray]], stats) -> list[dict]:
        """Test records z-scored with the TRAINING statistics (one raw list per layer, from UnseenFeatures.raw)."""
        import torch
        out = []
        for i, ep in enumerate(self.test_episodes.itertuples()):
            x = np.stack([L.zscore(raw[i], m, s) for raw, (m, s, _) in zip(raws, stats)], axis=1)
            out.append(L._record(torch.from_numpy(x)[None], ep))
        return out

    def layer_records(self, layers, source: L.LayerSource | None = None, raws=None):
        """(train records, test records, per-layer training statistics) for one or more layers."""
        source = source or L.LayerSource(self.seen, list(layers))
        train, test, stats = source.fold_records(self.fold, "full")   # dry-run: exactly LOTO's fold T
        if self.cfg.test == "unseen":
            if test:
                raise RuntimeError("seen records were built as test records in unseen mode")
            raws = raws if raws is not None else [self.unseen.raw(l) for l in layers]
            test = self.unseen_test_records(raws, stats)
        self.check_train(train)
        self.check_test(test)
        return train, test, stats

    def avg_records(self, members):
        import torch
        if self.cfg.test == "dry-run":
            src = L.AvgSource(self.seen, members, [self.fold], log=self.log)
            train, test, digests = src.fold_records(self.fold, "full")
        else:
            acc = None

            def add_unseen(layer, member_stats):
                nonlocal acc
                mean, sd = member_stats[self.fold.held_out]
                raw = self.unseen.raw(layer)
                if acc is None:
                    acc = [np.zeros(x.shape, np.float32) for x in raw]
                for a, x in zip(acc, raw):
                    a += (x.astype(np.float32) - mean) / sd

            src = L.AvgSource(self.seen, members, [self.fold], log=self.log, on_member=add_unseen)
            train, empty, digests = src.fold_records(self.fold, "full")
            if empty:
                raise RuntimeError("seen records were built as test records in unseen mode")
            for a in acc:
                a /= len(members)
            test = [L._record(torch.from_numpy(a).view(1, a.shape[0], 1, a.shape[1]), ep)
                    for a, ep in zip(acc, self.test_episodes.itertuples())]
        self.check_train(train)
        self.check_test(test)
        return train, test, digests


# ----------------------------------------------------------------------------------------------- outputs
def det_dir(out: Path, det: str) -> Path:
    return Path(out) / "detectors" / det


def seed_row_path(out: Path, det: str, seed: int) -> Path:
    return det_dir(out, det) / f"seed{int(seed)}.json"


def scores_file(out: Path, det: str, seed: int) -> Path:
    return det_dir(out, det) / f"seed{int(seed)}.scores.npz"


def save_scores(path: Path, data: EvalInput, ep_scores: np.ndarray, prov: dict) -> None:
    """loto.save_scores' layout (flat float32 per-step scores over FULL rollouts + offsets, labels, B4 horizons, task
    and trajectory ids, B4 episode scores) plus the provenance as a JSON string."""
    lengths = np.array([len(x) for x in data.step_scores], dtype=np.int64)
    ds._write_npz_atomic(path, step_scores=np.concatenate([np.asarray(x, np.float32).reshape(-1)
                                                           for x in data.step_scores]),
                         offsets=np.concatenate([[0], np.cumsum(lengths)]), labels=np.asarray(data.labels, np.float32),
                         horizons=np.asarray(data.horizons, np.int64), task_ids=np.asarray(data.task_ids, np.int64),
                         trajectory_ids=np.asarray(data.trajectory_ids, dtype=str),
                         episode_scores=np.asarray(ep_scores, np.float64),
                         provenance=np.asarray(json.dumps(prov, sort_keys=True)))


def row_done(out: Path, det: str, seed: int, digest: str) -> bool:
    p = seed_row_path(out, det, seed)
    try:
        row = json.loads(p.read_text())
    except (OSError, ValueError):
        return False
    return (row.get("completed") is True and row.get("provenance", {}).get("config_digest") == digest
            and scores_file(out, det, seed).exists())


def _eval_input(test_records, scores, test_episodes) -> EvalInput:
    eps = test_episodes.set_index("trajectory_id")
    ids = [r["trajectory_ids"][0] for r in test_records]
    labels = np.array([float(r["labels"].reshape(-1)[0]) for r in test_records])
    horizons = np.array([min(int(eps.at[t, "length"]), int(eps.at[t, "task_min_step"])) for t in ids], np.int64)
    tasks = np.array([int(r["task_ids"][0]) for r in test_records], np.int64)
    return EvalInput([np.asarray(x, np.float32).astype(np.float64) for x in scores], labels, horizons, tasks, ids)


def write_result(out: Path, cfg: N3Config, det: str, seed: int, test_records, scores, prov: dict, extra: dict,
                 test_episodes, log=print) -> dict:
    data_in = _eval_input(test_records, scores, test_episodes)   # float32 as saved, back to float64
    ep = episode_scores(data_in.step_scores, data_in.horizons)
    y = np.asarray(data_in.labels).astype(int)
    roc, pr, tpr = _ranking_metrics(y, ep)
    per_task = {str(t): L._json_safe(L.rank_auc(y[data_in.task_ids == t], ep[data_in.task_ids == t]))
                for t in sorted(set(data_in.task_ids.tolist()))}
    save_scores(scores_file(out, det, seed), data_in, ep, prov)   # before the row: a completed row has its scores
    row = {"detector": det, "role": ROLES[det], "seed": int(seed), "test": cfg.test, "heldout_task": cfg.heldout_task,
           "test_tasks": cfg.test_tasks, "n_test_rollouts": len(test_records), "n_test_failures": int(y.sum()),
           "test_roc_auc": L._json_safe(roc), "test_pr_auc": L._json_safe(pr), "test_tpr_at_5_fpr": L._json_safe(tpr),
           "test_roc_auc_by_task": per_task, **extra, "peak_rss_gb": round(ds._peak_rss_gb(), 2),
           "threads": ds._threads(), "torch": ds._torch_version(), "scores_file": scores_file(out, det, seed).name,
           "provenance": prov, "TEMPORARY": cfg.temporary, "written_utc": ds._utc_now(), "completed": True}
    ds._write_json_atomic(seed_row_path(out, det, seed), row)
    shown = "n/a" if math.isnan(roc) else f"{roc:.3f}"
    log(f"{det} seed {seed}: test ROC-AUC {shown} ({len(test_records)} episodes)"
        + ("  [TEMPORARY settings]" if cfg.temporary else ""))
    return row


def _write_det_config(out: Path, cfg: N3Config, det: str, data: N3Data, prov: dict, extra: dict | None = None):
    doc = {"detector": det, "role": ROLES[det], "settings": detector_settings(cfg, det), **(extra or {}),
           "train_tasks": list(data.train_tasks), "n_train_rollouts": len(data.train_episodes),
           "test_tasks": cfg.test_tasks, "test_trajectory_ids": data.test_episodes.trajectory_id.tolist(),
           "provenance": prov, "TEMPORARY": cfg.temporary}
    path = det_dir(out, det) / "config.json"
    if path.exists():
        old = json.loads(path.read_text())
        if old.get("provenance", {}).get("config_digest") != prov["config_digest"]:
            raise GuardError(f"{path} was written with a different configuration")
    ds._write_json_atomic(path, doc)


def _common(train, holdout, digest, n_stat_rows) -> dict:
    return {"n_train_rollouts": len(train), "n_train_steps": int(sum(int(r["mask"].sum()) for r in train)),
            "n_holdout_rollouts": len(holdout), "holdout_trajectory_ids": holdout, "train_stats_digest": digest,
            "train_stats_rows": n_stat_rows}


# ----------------------------------------------------------------------------------------------- groups
def _todo(out, cfg, dets, digest):
    return {d: [s for s in cfg.seeds if not row_done(out, d, s, digest)] for d in dets}


def run_layers(out, cfg, data, prov, log, dets):
    probe = L.make_probe(cfg.probe_overrides)
    digest = prov["config_digest"]
    for det in dets:
        layer = cfg.layer_of(det)
        _write_det_config(out, cfg, det, data, prov, {"layer": layer, "layer_name": data.names[layer],
                                                      "loto_detector": f"L{layer:02d}"})
        seeds = [s for s in cfg.seeds if not row_done(out, det, s, digest)]
        if not seeds:
            log(f"{det}: every seed already complete; reusing")
            continue
        t0 = time.time()
        train, test, stats = data.layer_records([layer])
        load_s = time.time() - t0
        for seed in seeds:
            hold = L.holdout_ids(train, seed) if probe.early_stopping_patience else []
            t1 = time.time()
            fitted = probe.fit(train, seed)
            scores = fitted.step_scores(test)
            fit = dict(fitted.fit_info)
            fit.pop("train_loss", None)
            write_result(out, cfg, det, seed, test, scores, prov,
                         {**_common(train, hold, L.stats_digest(stats), int(stats[0][2])), "layer": layer,
                          "fit": json.dumps(fit, sort_keys=True, default=str), "load_s": round(load_s, 2),
                          "fit_s": round(time.time() - t1, 2)}, data.test_episodes, log)
        del train, test


def run_avg(out, cfg, data, prov, log, dets):
    (det,) = dets
    probe = L.make_probe(cfg.probe_overrides)
    members = ds.avg_layer_members(data.names)
    _write_det_config(out, cfg, det, data, prov, {"avg_members": members, "layer_name": ds.AVG_NAME,
                                                  "loto_detector": LOTO_NAME[det]})
    seeds = [s for s in cfg.seeds if not row_done(out, det, s, prov["config_digest"])]
    if not seeds:
        log(f"{det}: every seed already complete; reusing")
        return
    t0 = time.time()
    train, test, digests = data.avg_records(members)
    digest = hashlib.sha256("".join(digests).encode()).hexdigest()[:16]
    load_s = time.time() - t0
    for seed in seeds:
        hold = L.holdout_ids(train, seed) if probe.early_stopping_patience else []
        t1 = time.time()
        fitted = probe.fit(train, seed)
        fit = dict(fitted.fit_info)
        fit.pop("train_loss", None)
        write_result(out, cfg, det, seed, test, fitted.step_scores(test), prov,
                     {**_common(train, hold, digest, int(sum(r["features"].shape[1] for r in train))),
                      "fit": json.dumps(fit, sort_keys=True, default=str), "load_s": round(load_s, 2),
                      "fit_s": round(time.time() - t1, 2)}, data.test_episodes, log)


def _f3_fit(out, cfg, det, seed, train, test, layers, label):
    over = {**(cfg.f3_overrides or {}), "layers": list(layers)}
    s = {**L.F3_SETTINGS, **over}
    hold = L.holdout_ids(train, seed, s["es_holdout_fraction"]) if s["early_stopping_patience"] else []
    run_dir = det_dir(out, det) / "fusion_runs" / f"seed{seed}"
    t1 = time.time()
    scores, fr = L.run_f3(train, test, seed, run_dir, over, label=label)
    fit = {k: fr.get(k) for k in ("chosen_epoch", "epochs_run", "selection", "n_fit_rollouts", "n_holdout_rollouts",
                                  "trainable_parameters", "layer_weights")}
    if fit["n_holdout_rollouts"] != len(hold):
        raise RuntimeError("fusion_runner's holdout differs from the training holdout")
    return scores, hold, fit, time.time() - t1


def run_f3_group(out, cfg, data, prov, log, dets):
    (det,) = dets
    layers = list({**L.F3_SETTINGS, **(cfg.f3_overrides or {})}["layers"])
    _write_det_config(out, cfg, det, data, prov, {"layers": layers, "loto_detector": LOTO_NAME[det]})
    seeds = [s for s in cfg.seeds if not row_done(out, det, s, prov["config_digest"])]
    if not seeds:
        log(f"{det}: every seed already complete; reusing")
        return
    t0 = time.time()
    train, test, stats = data.layer_records(layers)
    load_s = time.time() - t0
    for seed in seeds:
        scores, hold, fit, fit_s = _f3_fit(out, cfg, det, seed, train, test, layers, f"N3 F-3 ({cfg.test})")
        write_result(out, cfg, det, seed, test, scores, prov,
                     {**_common(train, hold, L.stats_digest(stats), int(stats[0][2])), "layers": layers,
                      "fit": json.dumps(fit, sort_keys=True, default=str), "load_s": round(load_s, 2),
                      "fit_s": round(fit_s, 2)}, data.test_episodes, log)


# -- EM+L ---------------------------------------------------------------------------------------------------------
def inner_selection(out, cfg, data, log=print) -> dict:
    """em*, late* by an inner LOTO over the TRAINING tasks: for each candidate layer and inner held-out task j, the B6
    probe trained on the training tasks minus j (statistics and holdout from those), scoring j. Candidate AUC = pooled
    inner OOF ROC-AUC (B4), mean over seeds; loto_emL.choose_layer (ties within 0.1 pp -> later layer). The test set
    plays no part. Dry-run with held-out T: equals loto_emL's selection for outer fold T. Unseen: the inner folds are
    the first-pass LOTO folds of the 7 seen tasks. Per-candidate results are saved and reused on a resubmit."""
    probe = L.make_probe(cfg.probe_overrides)
    digest = config_digest(cfg)
    inner_dir = Path(out) / "eml" / "inner"
    tasks = list(data.train_tasks)
    eps = data.seen.episodes.set_index("trajectory_id")
    table = {}
    for layer in tuple(cfg.em_layers) + tuple(cfg.late_layers):
        path = inner_dir / f"L{layer:02d}.json"
        if path.exists():
            doc = json.loads(path.read_text())
            if doc.get("config_digest") == digest and doc.get("completed") is True:
                table[layer] = doc
                continue
        src = L.LayerSource(data.seen, [layer])
        per_seed = {s: [] for s in cfg.seeds}
        for j in tasks:
            inner_train = tuple(t for t in tasks if t != j)
            train, tests, _ = E.task_records(src, inner_train, (j,))
            if E._tasks_of(train) != set(inner_train) or E._tasks_of(tests[j]) != {j}:
                raise RuntimeError("inner records hold the wrong tasks")
            for seed in cfg.seeds:
                per_seed[seed].append(E._eval_input(tests[j], probe.fit(train, seed).step_scores(tests[j]), eps))
        aucs = {}
        for seed, parts in per_seed.items():
            d = E._concat(parts)
            ds._mkdir_shared(inner_dir)
            L.save_scores(inner_dir / f"L{layer:02d}_seed{seed}.scores.npz", d,
                          episode_scores(d.step_scores, d.horizons))
            d = ds.load_eval_input(inner_dir / f"L{layer:02d}_seed{seed}.scores.npz")   # as saved (float32)
            s = episode_scores(d.step_scores, d.horizons)
            aucs[str(seed)] = L.oof_metrics(np.asarray(d.labels).astype(int), s, np.asarray(d.task_ids))["roc_auc"]
        doc = {"layer": layer, "inner_tasks": tasks, "inner_roc_auc_by_seed": aucs,
               "inner_roc_auc": float(np.mean(list(aucs.values()))), "config_digest": digest, "completed": True}
        ds._write_json_atomic(path, doc)
        log(f"EM+L inner L{layer:02d}: pooled inner ROC-AUC {doc['inner_roc_auc']:.4f}")
        table[layer] = doc
        del src
    mean = {l: table[l]["inner_roc_auc"] for l in table}
    sel = {"em_layer": E.choose_layer({l: mean[l] for l in cfg.em_layers}),
           "late_layer": E.choose_layer({l: mean[l] for l in cfg.late_layers}),
           "inner_roc_auc": {f"L{l:02d}": v for l, v in sorted(mean.items())}, "inner_tasks": tasks,
           "em_candidates": list(cfg.em_layers), "late_candidates": list(cfg.late_layers), "tie_rule": E.TIE_RULE,
           "config_digest": digest}
    ds._write_json_atomic(Path(out) / "eml" / "selection.json", sel)
    log(f"EM+L selection: em* = L{sel['em_layer']:02d}, late* = L{sel['late_layer']:02d}")
    return sel


def _emlscore_component(train, test, seed, probe) -> dict:
    """loto_emL._emlscore_component without its LOTO-fold check (the arithmetic is the same)."""
    fitted = probe.fit(train, seed)
    train_scores = [np.asarray(x, np.float32).astype(np.float64) for x in fitted.step_scores(train)]
    heldout = [np.asarray(x, np.float32).astype(np.float64) for x in fitted.step_scores(test)]
    mean, std = E.score_stats(train_scores)
    fit = dict(fitted.fit_info)
    fit.pop("train_loss", None)
    return {"train_scores": train_scores, "heldout_scores": heldout, "mean": mean, "std": std, "fit": fit}


def run_eml(out, cfg, data, prov, log, dets):
    digest = prov["config_digest"]
    todo = _todo(out, cfg, dets, digest)
    sel = inner_selection(out, cfg, data, log)
    layers = [int(sel["em_layer"]), int(sel["late_layer"])]
    for det in dets:
        _write_det_config(out, cfg, det, data, prov, {"selected_layers": layers, "selection": sel,
                                                      "loto_detector": LOTO_NAME[det]})
    if not any(todo.values()):
        log("EM+L: every seed already complete; reusing")
        return
    raws = [data.unseen.raw(l) for l in layers] if cfg.test == "unseen" else None   # each unseen layer read once
    arrays = [data.seen.read_layer(l) for l in layers]
    sums = [L.task_sums(data.seen.episodes, a) for a in arrays]
    if todo.get(L.EMLF3):
        src = L.LayerSource(data.seen, layers, arrays=arrays, sums=sums)
        train, test, stats = data.layer_records(layers, src, raws)
        for seed in todo[L.EMLF3]:
            scores, hold, fit, fit_s = _f3_fit(out, cfg, L.EMLF3, seed, train, test, layers,
                                               f"N3 EM+L F3 L{layers[0]}+L{layers[1]}")
            write_result(out, cfg, L.EMLF3, seed, test, scores, prov,
                         {**_common(train, hold, L.stats_digest(stats), int(stats[0][2])), "layers": layers,
                          "em_layer": layers[0], "late_layer": layers[1], "fit": json.dumps(fit, sort_keys=True,
                                                                                          default=str),
                          "fit_s": round(fit_s, 2)}, data.test_episodes, log)
        del train, test
    if todo.get(L.EMLSCORE):
        probe = L.make_probe(cfg.probe_overrides)
        comps, test, digests = {s: [] for s in todo[L.EMLSCORE]}, None, []
        for k, layer in enumerate(layers):
            src = L.LayerSource(data.seen, [layer], arrays=[arrays[k]], sums=[sums[k]])
            train, test_l, stats = data.layer_records([layer], src, [raws[k]] if raws is not None else None)
            digests.append(L.stats_digest(stats))
            test = test if test is not None else test_l
            for seed in todo[L.EMLSCORE]:
                hold = L.holdout_ids(train, seed) if probe.early_stopping_patience else []
                c = _emlscore_component(train, test_l, seed, probe)
                c.update(hold=hold, layer=layer)
                comps[seed].append(c)
            n_train = {"n_train_rollouts": len(train),
                       "n_train_steps": int(sum(int(r["mask"].sum()) for r in train))}
            del train, test_l
        for seed in todo[L.EMLSCORE]:
            cs = comps[seed]
            if cs[0]["hold"] != cs[1]["hold"]:
                raise RuntimeError("the two probes drew different early-stopping holdouts")
            scores = E.combine_scores([(c["heldout_scores"], c["mean"], c["std"]) for c in cs])
            components = {f"L{c['layer']:02d}": {"score_mean": c["mean"], "score_std": c["std"], "fit": c["fit"]}
                          for c in cs}
            write_result(out, cfg, L.EMLSCORE, seed, test, scores, prov,
                         {**_common([], cs[0]["hold"], hashlib.sha256("".join(digests).encode()).hexdigest()[:16],
                                    None), **n_train, "layers": layers, "em_layer": layers[0],
                          "late_layer": layers[1], "components": json.dumps(components, sort_keys=True, default=str)},
                         data.test_episodes, log)


# -- SAFE baselines -------------------------------------------------------------------------------------------------
def safe_order(episodes):
    """SAFE's rollout order (openvla_cache.load_rollouts): the train split, then seen_val, each in episodes.csv order."""
    return [ep for split in ("train", "seen_val") for ep in episodes.itertuples() if ep.split == split]


def _meta(ep) -> dict:
    return {"trajectory_id": ep.trajectory_id, "task_id": int(ep.task_id), "success": 1 - int(ep.failure),
            "task_min_step": int(ep.task_min_step), "episode_idx": int(getattr(ep, "episode_idx", -1)),
            "task_name": str(getattr(ep, "task_name", ""))}


def safe_inputs(data: N3Data, cfg: N3Config, arrays, raw_test, stats=None):
    """(train rollouts, test rollouts, test records-like list) for SAFE: L32 features, raw or z-scored with the
    training statistics. The test features come from the in-memory arrays (dry-run) / the one unseen read."""
    train_eps = safe_order(data.train_episodes)
    tf = lambda x: L.zscore(x, stats[0], stats[1]) if stats is not None else np.asarray(x, np.float32)  # noqa: E731
    train_x = [tf(arrays[ep.split][ep.row_start:ep.row_end]) for ep in train_eps]
    if cfg.test == "dry-run":
        test_eps = list(data.test_episodes.itertuples())
        test_x = [tf(arrays[ep.split][ep.row_start:ep.row_end]) for ep in test_eps]
    else:
        test_eps = list(data.test_episodes.itertuples())
        test_x = [tf(x) for x in raw_test]
    return (SA.make_rollouts(train_x, [_meta(e) for e in train_eps]),
            SA.make_rollouts(test_x, [_meta(e) for e in test_eps]), train_eps, test_eps)


def _pseudo_records(test_eps):
    """Minimal test records (ids, labels, task ids) for write_result."""
    import torch
    return [{"trajectory_ids": [e.trajectory_id], "labels": torch.tensor([float(e.failure)]),
             "task_ids": [int(e.task_id)], "mask": torch.ones(1, int(e.length), dtype=torch.bool)} for e in test_eps]


def run_safe(out, cfg, data, prov, log, dets):
    check_not_dropped(dets)
    if not set(dets) <= set(SAFE_DETECTORS):
        raise ValueError(f"not N3 SAFE detectors: {sorted(set(dets) - set(SAFE_DETECTORS))}")
    digest = prov["config_digest"]
    layer = cfg.l32
    for det in dets:
        _write_det_config(out, cfg, det, data, prov, {"layer": layer, "layer_name": data.names[layer],
                                                      "training_order": "train split then seen_val, episodes.csv "
                                                                        "order (as openvla_cache.load_rollouts)"})
    todo = _todo(out, cfg, dets, digest)
    if not any(todo.values()):
        log("SAFE: every seed already complete; reusing")
        return
    t0 = time.time()
    arrays = data.seen.read_layer(layer)
    raw_test = data.unseen.raw(layer) if cfg.test == "unseen" else None     # the job's single unseen read
    sums = L.task_sums(data.seen.episodes, arrays)
    stats = L.fold_stats(sums, data.train_tasks)
    load_s = time.time() - t0
    for det in dets:
        if not todo[det]:
            log(f"{det}: every seed already complete; reusing")
            continue
        normalize = SA.SAFE_SPECS[det]["normalize"]
        train_r, test_r, train_eps, test_eps = safe_inputs(data, cfg, arrays, raw_test, stats if normalize else None)
        if {int(e.task_id) for e in train_eps} != set(data.train_tasks) or len(train_r) != len(data.train_episodes):
            raise RuntimeError("SAFE training rollouts are not the training episodes")
        recs = _pseudo_records(test_eps)
        data.check_test(recs)
        for seed in todo[det]:
            fitted = SA.fit(det, train_r, seed, overrides=cfg.safe_args(det), log=log)
            scores = fitted.step_scores(test_r)
            write_result(out, cfg, det, seed, recs, scores, prov,
                         {"n_train_rollouts": len(train_r), "n_train_steps": int(sum(len(r.hidden_states)
                                                                                     for r in train_r)),
                          "n_holdout_rollouts": 0, "holdout_trajectory_ids": [],
                          "train_stats_digest": L.stats_digest([stats]) if normalize else None,
                          "normalized": bool(normalize), "fit": json.dumps(fitted.fit_info, sort_keys=True,
                                                                           default=str),
                          "load_s": round(load_s, 2), "fit_s": fitted.fit_info.get("fit_s")}, data.test_episodes, log)
            del fitted
        del train_r, test_r


RUNNERS = {"layers": run_layers, "avg": run_avg, "F3": run_f3_group, "eml": run_eml, "safe": run_safe}


def check_not_dropped(names) -> None:
    """Refuse D3 / safe_lstm (dropped from the pre-registration before sign-off for compute time)."""
    bad = [n for n in names if n in DROPPED]
    if bad:
        raise GuardError(f"{', '.join(DROPPED[n] for n in bad)} was dropped from the N3 pre-registration before "
                         "sign-off (compute time); it is not part of any N3 run")


def group_for_index(index: int, cfg: N3Config | None = None) -> str:
    groups = cfg.groups if cfg is not None else GROUP_ORDER
    if not 0 <= int(index) < len(groups):
        raise ValueError(f"array index {index} outside 0..{len(groups) - 1} ({', '.join(groups)})")
    return groups[int(index)]


def group_done_path(out: Path, group: str) -> Path:
    return Path(out) / "groups" / f"{group}.json"


def run_group(cfg: N3Config, group: str, out: Path, loader: Path = ds.DEFAULT_LOADER, reason: str = "",
              submission: str = "", confirm: str | None = None, log=print, on_progress=None) -> dict:
    """One scoring job. Unseen mode: the guard runs first, before any file (cache or output) is opened."""
    check_not_dropped([group])
    if cfg.test == "unseen":
        check_unseen_unlock(cfg.allow_unseen, confirm, eml=cfg.eml)
    if group not in GROUPS or group not in cfg.groups:
        raise ValueError(f"unknown group {group!r} (groups: {', '.join(cfg.groups)})")
    out = Path(out)
    if (out / COMPLETE).exists():
        raise GuardError(f"{out / COMPLETE} exists: this N3 run is finished")
    cache_sha = hashlib.sha256((Path(cfg.cache_dir) / "manifest.json").read_bytes()).hexdigest()  # for the lock
    begin(out, cfg, group, cache_sha, reason, submission, log)
    prov = provenance(cfg, cache_sha)
    dets = [d for d in GROUPS[group] if d in cfg.detectors]
    if all(row_done(out, d, s, prov["config_digest"]) for d in dets for s in cfg.seeds):
        log(f"group {group}: every detector and seed already complete (same commit and config); nothing to read")
    else:
        unseen = UnseenFeatures(cfg.cache_dir, loader, cfg.pool, log, on_progress, unlocked=True) \
            if cfg.test == "unseen" else None
        data = N3Data(cfg, loader, log, on_progress, unseen)
        if data.identity()["manifest_sha256"] != cache_sha:
            raise RuntimeError("cache manifest changed during the job")
        log(f"N3 {group} ({cfg.test}{'' if cfg.test == 'unseen' else f', held-out task {cfg.heldout_task}'}): "
            f"train tasks {list(data.train_tasks)} ({len(data.train_episodes)} episodes), test tasks "
            f"{cfg.test_tasks} ({len(data.test_episodes)} episodes), seeds {list(cfg.seeds)}")
        RUNNERS[group](out, cfg, data, prov, log, dets)
        if unseen is not None:
            log(f"unseen layers read in this job (once each): {sorted(unseen.loaded)}")
    files = sorted(p for d in dets for p in det_dir(out, d).glob("seed*.*"))
    missing = [f"{d} seed {s}" for d in dets for s in cfg.seeds if not row_done(out, d, s, prov["config_digest"])]
    if missing:
        raise RuntimeError(f"group {group} finished with missing rows: {missing}")
    doc = {"group": group, "detectors": dets, "provenance": prov, "written_utc": ds._utc_now(),
           "files": {str(p.relative_to(out)): _sha_file(p) for p in files}, "completed": True}
    ds._write_json_atomic(group_done_path(out, group), doc)
    log(f"group {group} complete ({len(files)} files)")
    return doc


# ----------------------------------------------------------------------------------------------- statistics
def load_detector(out: Path, det: str, cfg: N3Config, digest: str) -> L.OOF:
    scores, labels, tasks, ids = {}, None, None, None
    for seed in cfg.seeds:
        if not row_done(out, det, seed, digest):
            raise Incomplete({det: [f"seed {seed}"]})
        d = ds.load_eval_input(scores_file(out, det, seed))
        with np.load(scores_file(out, det, seed)) as z:
            stored = z["episode_scores"]
        s = episode_scores(d.step_scores, d.horizons)
        if not np.array_equal(s, stored):
            raise ValueError(f"{det} seed {seed}: stored episode scores differ from B4 on the stored step scores")
        y, t = np.asarray(d.labels).astype(int), np.asarray(d.task_ids).astype(np.int64)
        if ids is not None and (d.trajectory_ids != ids or not np.array_equal(y, labels)):
            raise ValueError(f"{det}: seeds scored different episodes")
        ids, labels, tasks, scores[int(seed)] = d.trajectory_ids, y, t, s
    conf = json.loads((det_dir(out, det) / "config.json").read_text())
    return L.OOF(det, conf.get("layer"), conf.get("layer_name") or det, bool(conf.get("TEMPORARY")), ids, labels,
                 tasks, scores)


def holm(pvalues: list[float], alpha: float = SECONDARY_ALPHA) -> tuple[list[float], list[bool]]:
    """Holm step-down: adjusted p_(i) = max_{j<=i} min(1, (m - j + 1) p_(j)) over the ascending p; reject iff the
    adjusted p < alpha (equivalently: sequential rejection stops at the first p_(i) >= alpha / (m - i + 1)).
    A NaN p counts as 1."""
    p = np.array([1.0 if (v is None or not np.isfinite(v)) else float(v) for v in pvalues])
    m = len(p)
    order = np.argsort(p, kind="mergesort")
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj.tolist(), [bool(a < alpha) for a in adj]


def paired(ev: dict, det: str, ref: str, metric: str, ci: float) -> dict:
    """Paired difference det - ref on the SAME resamples (both seed-averaged inside each resample)."""
    mine, theirs = _seed_mean_point(ev, det, metric), _seed_mean_point(ev, ref, metric)
    d = np.asarray(ev["boots"][det][metric], np.float64) - np.asarray(ev["boots"][ref][metric], np.float64)
    point = mine - theirs
    lo, hi = L.percentile_ci(d, ci)
    return {"detector": det, "reference": ref, "metric": metric, "detector_value": mine, "reference_value": theirs,
            "delta": point, "delta_pp": 100 * point, "ci_level": ci, "ci_low": lo, "ci_high": hi,
            "ci_low_pp": 100 * lo, "ci_high_pp": 100 * hi, "p_two_sided": L.bootstrap_p_two_sided(d),
            "n_resamples": int(np.isfinite(d).sum())}


def _seed_mean_point(ev, det, metric) -> float:
    """The seed-mean metric on the full test set (as loto._seed_mean)."""
    v = [m[metric] for m in ev["point"][det].values()]
    return float(np.nanmean(v)) if not all(math.isnan(x) for x in v) else float("nan")


def compare_with_loto(out: Path, cfg: N3Config, dirs, log=print) -> list[dict]:
    """Dry-run only: N3 detector scores vs the LOTO fold-T rows (task{T}_seed{s}) of the matching LOTO detector."""
    rows = []
    for det in cfg.detectors:
        name = f"L{cfg.layer_of(det):02d}" if det in LAYER_DETECTORS else LOTO_NAME.get(det)
        if name is None:
            continue
        src = next((Path(d) / name for d in dirs if (Path(d) / name / "config.json").exists()), None)
        for seed in cfg.seeds:
            r = {"detector": det, "loto_detector": name, "seed": seed, "heldout_task": cfg.heldout_task}
            row_p = None if src is None else L.row_path(src, cfg.heldout_task, seed)
            if row_p is None or not L.check_row(row_p, name, cfg.heldout_task, seed)[0]:
                rows.append({**r, "available": False, "verdict": "no LOTO row"})
                continue
            loto = ds.load_eval_input(ds.scores_path(row_p))
            loto_row = json.loads(row_p.read_text())
            mine = ds.load_eval_input(scores_file(out, det, seed))
            mine_row = json.loads(seed_row_path(out, det, seed).read_text())
            same_ids = loto.trajectory_ids == mine.trajectory_ids
            same_len = same_ids and all(len(a) == len(b) for a, b in zip(loto.step_scores, mine.step_scores))
            diff = max(float(np.max(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64))))
                       for a, b in zip(loto.step_scores, mine.step_scores)) if same_len else float("nan")
            ep_diff = float(np.max(np.abs(episode_scores(loto.step_scores, loto.horizons)
                                          - episode_scores(mine.step_scores, mine.horizons)))) if same_len else \
                float("nan")
            verdict = ("identical" if diff == 0.0 else "within 1e-6" if diff <= 1e-6 else "DIFFERS") if same_len \
                else "DIFFERENT EPISODES"
            rows.append({**r, "available": True, "same_trajectory_ids": same_ids, "max_abs_step_diff": diff,
                         "max_abs_episode_diff": ep_diff,
                         "stats_digest_match": loto_row.get("fold_stats_digest") == mine_row.get("train_stats_digest"),
                         "holdout_match": loto_row.get("holdout_trajectory_ids") == mine_row.get(
                             "holdout_trajectory_ids"),
                         "loto_threads": loto_row.get("threads"), "n3_threads": mine_row.get("threads"),
                         "loto_torch": loto_row.get("torch"), "n3_torch": mine_row.get("torch"), "verdict": verdict})
            log(f"compare {det} vs LOTO {name} task {cfg.heldout_task} seed {seed}: {verdict} "
                f"(max |diff| {diff:.3g})")
    return rows


def aggregate(cfg: N3Config, out: Path, compare_loto=(), reason: str = "", submission: str = "", log=print,
              confirm: str | None = None) -> dict:
    """Statistics from the per-detector score files only (never the cache), then COMPLETE."""
    import pandas as pd
    if cfg.test == "unseen":
        check_unseen_unlock(cfg.allow_unseen, confirm, eml=cfg.eml)
    out = Path(out)
    if (out / COMPLETE).exists():
        raise GuardError(f"{out / COMPLETE} exists: the statistics were already written")
    rc = out / RUN_CONFIG
    cache_sha = json.loads(rc.read_text())["provenance"]["cache_manifest_sha256"] if rc.exists() else None
    begin(out, cfg, "aggregate", cache_sha, reason, submission, log)
    prov = provenance(cfg, cache_sha)
    digest = prov["config_digest"]
    gaps = {g: "not complete" for g in cfg.groups if not group_done_path(out, g).exists()}
    gaps.update({d: f"seed {s}" for d in cfg.detectors for s in cfg.seeds if not row_done(out, d, s, digest)})
    if gaps:
        raise Incomplete(gaps)
    for g in cfg.groups:
        doc = json.loads(group_done_path(out, g).read_text())
        if doc["provenance"]["config_digest"] != digest or doc["provenance"]["cache_manifest_sha256"] != cache_sha:
            raise GuardError(f"group {g} was computed with another configuration or cache")
        for rel, sha in doc["files"].items():
            if _sha_file(out / rel) != sha:
                raise GuardError(f"{rel} changed after its group finished")
    oofs = [load_detector(out, d, cfg, digest) for d in cfg.detectors]
    base = oofs[0]
    for o in oofs[1:]:
        if o.ids != base.ids or not np.array_equal(o.labels, base.labels) or not np.array_equal(o.tasks, base.tasks):
            raise ValueError(f"{o.detector} was scored on different test episodes than {base.detector}")
    if set(base.tasks.tolist()) != set(cfg.test_tasks):
        raise ValueError(f"test episodes cover tasks {sorted(set(base.tasks.tolist()))}, expected {cfg.test_tasks}")
    t0 = time.time()
    log(f"bootstrap: {cfg.bootstrap} resamples (task x outcome strata, seed-averaged) for {len(oofs)} detectors")
    ev = L.evaluate_oofs(oofs, reference="A1", n_boot=cfg.bootstrap, ci=DESCRIPTIVE_CI, seed=cfg.bootstrap_seed,
                         strata=STRATA)
    log(f"bootstrap done in {time.time() - t0:.0f} s")
    stats_dir = out / "stats"
    ds._mkdir_shared(stats_dir)
    pcols = {k: prov[k] for k in ("git_commit", "config_digest", "prereg_sha256", "cache_manifest_sha256", "test",
                                  "heldout_task", "allow_unseen", "temporary")}
    # per detector
    summary, per_task = [], []
    for o in oofs:
        pts = ev["point"][o.detector]
        r = {"detector": o.detector, "role": ROLES[o.detector], "n_seeds": len(pts), "seeds": " ".join(map(str, pts)),
             "n_episodes": len(o.ids), "n_failures": int(o.labels.sum()), "n_tasks": len(np.unique(o.tasks))}
        for k in METRICS:
            v = np.array([m[k] for m in pts.values()], np.float64)
            r[f"{k}_mean"] = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
            r[f"{k}_std"] = float(np.std(v[np.isfinite(v)], ddof=1)) if np.isfinite(v).sum() > 1 else float("nan")
            r[f"{k}_ci95_low"], r[f"{k}_ci95_high"] = L.percentile_ci(ev["boots"][o.detector][k], DESCRIPTIVE_CI)
            for s, m in sorted(pts.items()):
                r[f"{k}_seed{s}"] = m[k]
        for t in sorted(cfg.test_tasks):
            v = np.array([m["per_task"][t] for m in pts.values()], np.float64)
            r[f"roc_auc_task{t}"] = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
            sel = o.tasks == t
            lo, hi = L.percentile_ci(ev["task_boots"][o.detector][t], DESCRIPTIVE_CI)
            per_task.append({"detector": o.detector, "task_id": t, "n_episodes": int(sel.sum()),
                             "n_failures": int(o.labels[sel].sum()), "roc_auc_mean": r[f"roc_auc_task{t}"],
                             "roc_auc_std": float(np.std(v[np.isfinite(v)], ddof=1)) if np.isfinite(v).sum() > 1
                             else float("nan"), "roc_auc_ci95_low": lo, "roc_auc_ci95_high": hi,
                             "ci_definition": "bootstrap over this task's episodes stratified by outcome (the task x "
                                              "outcome resamples restricted to the task), seed-averaged",
                             **{f"roc_auc_seed{s}": m["per_task"][t] for s, m in sorted(pts.items())}, **pcols})
        r.update(bootstrap_resamples=cfg.bootstrap, bootstrap_strata=STRATA, **pcols)
        summary.append(r)
    pd.DataFrame(summary).to_csv(stats_dir / "summary.csv", index=False)
    pd.DataFrame(per_task).to_csv(stats_dir / "per_task.csv", index=False)
    # tests
    primary = []
    for name, det, ref, metric in PRIMARY:
        p = paired(ev, det, ref, metric, PRIMARY_CI)
        primary.append({"test_id": name, **p, "alpha": PRIMARY_ALPHA, "significant": bool(p["p_two_sided"] < PRIMARY_ALPHA),
                        "ci_excludes_zero": bool(p["ci_low"] > 0 or p["ci_high"] < 0), **pcols})
    secondary = [paired(ev, det, ref, metric, SECONDARY_CI) for det, ref, metric in _secondary(cfg)]
    adj, rej = holm([s["p_two_sided"] for s in secondary], SECONDARY_ALPHA)
    for s, a, j in zip(secondary, adj, rej):
        s.update(holm_family_size=len(secondary), p_holm=a, alpha=SECONDARY_ALPHA, reject_holm=j, **pcols)
    pd.DataFrame(primary).to_csv(stats_dir / "primary.csv", index=False)
    pd.DataFrame(secondary).to_csv(stats_dir / "secondary.csv", index=False)
    ep_rows = []
    for o in oofs:
        for s, sc in o.scores.items():
            ep_rows.append(pd.DataFrame({"detector": o.detector, "seed": s, "trajectory_id": o.ids,
                                         "task_id": o.tasks, "failure": o.labels, "episode_score": sc}))
    ep_df = pd.concat(ep_rows)
    for k, v in pcols.items():
        ep_df[k] = v
    ep_df.to_csv(stats_dir / "episode_scores.csv", index=False)
    comparison = None
    if compare_loto:
        if cfg.test != "dry-run":
            raise ValueError("--compare-loto is for --test dry-run")
        comparison = compare_with_loto(out, cfg, compare_loto, log)
        cdf = pd.DataFrame(comparison)
        for k, v in pcols.items():
            cdf[k] = v
        cdf.to_csv(stats_dir / "compare_loto.csv", index=False)
    doc = {"provenance": prov, "primary": primary, "secondary": secondary, "summary": summary, "per_task": per_task,
           "compare_loto": comparison, "n_test_episodes": len(base.ids), "test_tasks": cfg.test_tasks,
           "notes": ["pooled ROC-AUC over all test episodes of one model per seed (no cross-fold mixing in N3)",
                     "per-task CIs reuse the task x outcome resamples restricted to each task, i.e. a bootstrap over "
                     "that task's episodes stratified by outcome"]}
    ds._write_json_atomic(stats_dir / "statistics.json", json.loads(json.dumps(doc, default=_nan_safe)))
    for p in primary:
        log(f"{p['test_id']}: {p['detector']} vs {p['reference']} on {p['metric']}: delta {p['delta_pp']:+.2f} pp, "
            f"97.5% CI [{p['ci_low_pp']:+.2f}, {p['ci_high_pp']:+.2f}], p {p['p_two_sided']:.4f}"
            + ("  [TEMPORARY settings]" if cfg.temporary else ""))
    # COMPLETE: only now, with the digest of every output file
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name not in (COMPLETE, RUNNING, ATTEMPTS)
                   and "_discarded" not in p.parts)
    complete = {"provenance": prov, "written_utc": ds._utc_now(),
                "files": {str(p.relative_to(out)): _sha_file(p) for p in files},
                "attempts": _read_attempts(out)}
    ds._write_json_atomic(out / COMPLETE, complete)
    try:
        (out / RUNNING).unlink()
    except FileNotFoundError:
        pass
    log(f"COMPLETE written ({len(files)} output files digested)")
    return {"stats_dir": stats_dir, "primary": primary, "secondary": secondary, "compare_loto": comparison}


def _nan_safe(v):
    return None if isinstance(v, float) and math.isnan(v) else str(v)


# ----------------------------------------------------------------------------------------------- SAFE validation
REFERENCES = {"D1": ("C1_safe_mlp", "C1 winner, seen_val, pooled B4 ROC-AUC seed 0 0.758930"),
              "D3": ("C2_safe_lstm", "C2 winner, seen_val"), "D4": ("C3_cosine_knn", "C3 winner, seen_val")}


def safe_check(cache_dir, out: Path, detectors=("D1", "D4"), seeds=(0, 1, 2), reference_root: Path | None = None,
               loader: Path = ds.DEFAULT_LOADER, overrides: dict | None = None, layer: int | None = None, log=print,
               score_tol: float = 1e-3) -> list[dict]:
    """Adapter validation on the C1-C3 protocol: train on the `train` split only (210 episodes), score seen_val (140),
    compare with the committed per-episode scores experiments/results/<C?>/scores_seen_val_s{seed}.csv
    (score_max_by_tms = SAFE's falert_early score) and their pooled ROC-AUC. Reads train and seen_val only."""
    import pandas as pd
    reference_root = Path(reference_root or ds.REPO_ROOT / "experiments" / "results")
    data = L.LotoData(cache_dir, loader, "mean", log=log)
    layer = SA.SAFE_LAYER if layer is None else int(layer)
    arrays = data.read_layer(layer)
    eps = data.episodes
    train_eps = [e for e in eps.itertuples() if e.split == "train"]
    val_eps = [e for e in eps.itertuples() if e.split == "seen_val"]
    tr = SA.make_rollouts([arrays["train"][e.row_start:e.row_end].astype(np.float32) for e in train_eps],
                          [_meta(e) for e in train_eps])
    va = SA.make_rollouts([arrays["seen_val"][e.row_start:e.row_end].astype(np.float32) for e in val_eps],
                          [_meta(e) for e in val_eps])
    rows = []
    out = Path(out)
    ds._mkdir_shared(out)
    for det in detectors:
        for seed in seeds:
            fitted = SA.fit(det, tr, seed, eval_splits=SA.EVAL_SPLITS, overrides=(overrides or {}).get(det), log=log)
            scores = fitted.step_scores(va)
            ep = np.array([float(np.max(s[:min(len(s), int(e.task_min_step))])) for s, e in zip(scores, val_eps)])
            y = np.array([int(e.failure) for e in val_eps])
            auc = _ranking_metrics(y, ep)[0]
            L.save_scores(out / f"{det}_seed{seed}.scores.npz",
                          EvalInput(scores, y.astype(float), np.array([min(len(s), int(e.task_min_step))
                                                                       for s, e in zip(scores, val_eps)]),
                                    np.array([int(e.task_id) for e in val_eps]), [e.trajectory_id for e in val_eps]),
                          ep)
            row = {"detector": det, "seed": seed, "n_train": len(tr), "n_seen_val": len(va), "roc_auc_b4": auc,
                   "fit": fitted.fit_info, "TEMPORARY": bool(overrides) or layer != SA.SAFE_LAYER}
            ref_dir, ref_note = REFERENCES.get(det, (None, None))
            ref = reference_root / ref_dir / f"scores_seen_val_s{seed}.csv" if ref_dir else None
            if ref is not None and ref.exists():
                df = pd.read_csv(ref).set_index("trajectory_id")
                same = sorted(df.index) == sorted(e.trajectory_id for e in val_eps)
                if same:
                    r = df.loc[[e.trajectory_id for e in val_eps], "score_max_by_tms"].to_numpy(np.float64)
                    d = np.abs(ep - r)
                    ref_auc = _ranking_metrics(df.loc[[e.trajectory_id for e in val_eps], "failure"].to_numpy(int),
                                               r)[0]
                    rel = float(np.max(d / np.maximum(np.abs(r), 1e-12)))
                    verdict = ("exact" if rel <= 1e-12 else            # up to the CSV's decimal round trip
                               "PASS (scores within rel tol)" if rel <= score_tol and abs(auc - ref_auc) <= 1e-6 else
                               "CLOSE (AUC within 0.005)" if abs(auc - ref_auc) <= 0.005 else "FAIL")
                    row.update(reference=str(ref.relative_to(reference_root)), reference_note=ref_note,
                               reference_roc_auc_b4=ref_auc, delta_roc_auc=auc - ref_auc,
                               max_abs_score_diff=float(d.max()), max_rel_score_diff=rel, verdict=verdict)
                else:
                    row.update(reference=str(ref), verdict="REFERENCE HAS OTHER EPISODES")
            else:
                row.update(reference=None, verdict="no reference file")
            log(f"safe-check {det} seed {seed}: seen_val ROC-AUC {auc:.6f}; {row['verdict']}"
                + (f" (reference {row['reference_roc_auc_b4']:.6f}, max |score diff| {row['max_abs_score_diff']:.3g})"
                   if "reference_roc_auc_b4" in row else ""))
            rows.append(row)
            ds._write_json_atomic(out / "safe_check.json", {"rows": rows, "git_commit": _git_state()[0],
                                                             "cache_manifest_sha256": data.identity()[
                                                                 "manifest_sha256"]})
    pd.DataFrame([{k: v for k, v in r.items() if k != "fit"} for r in rows]).to_csv(out / "safe_check.csv",
                                                                                   index=False)
    return rows
