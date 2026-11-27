"""W1 leave-one-task-out (LOTO) on synthetic caches only: folds, OOF coverage, no unseen_test access, no held-out
leakage into fold statistics / early-stopping holdout / training, avg and F3 paths, metrics, CLI and Slurm. CPU only.
Every number here is synthetic."""
import builtins
import json
import os
import shutil
import stat
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch

from failure_prob.engine import depth_sweep as ds
from failure_prob.engine import loto as L
from failure_prob.engine import sweep_plugins as SP
from failure_prob.engine.episode_metrics import episode_metrics
from synthetic_cache import make_synthetic_cache

AVG_NAMES = ["emb", "block01", "block02", "block03_postnorm", "block03_prenorm"]   # like v1: 0, 1-31, 32, 33
SEEN = [1, 2, 4, 6, 7, 8, 9]
FAST = {"epochs": 8}                                   # TEMPORARY probe (tests only); B6 otherwise
F3_TINY = {"layers": [1, 2, 4], "epochs": 3, "early_stopping_patience": 2}
REPO = ds.REPO_ROOT
SLURM_DIR = REPO / "scripts" / "carc"
quiet = lambda m: None  # noqa: E731


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    c = make_synthetic_cache(tmp_path_factory.mktemp("loto_cache") / "v1", n_layers=5, dim=8, signal_layer=2,
                             layer_names=AVG_NAMES, pools=("mean",), episodes_per_task=10)
    eps = pd.read_csv(c / "episodes.csv")
    seen = eps[eps.split != "unseen_test"]
    assert sorted(seen.task_id.unique()) == SEEN
    assert (seen.groupby("task_id").failure.nunique() == 2).all()          # every task has both outcomes
    assert (c / "features" / "mean" / "unseen_test" / "L02.npy").exists()  # the locked split is there
    return c


def cfg(cache, seeds=(0, 1)):
    return L.LotoConfig(cache_dir=str(cache), seeds=tuple(seeds))


@pytest.fixture(scope="module")
def run_root(cache, tmp_path_factory):
    """One LOTO folder with L02, L04 (the tests' reference), avg and a tiny F3, seeds 0 and 1."""
    out = tmp_path_factory.mktemp("loto_out")
    for det in ("L02", "L04", "avg"):
        L.run_detector(cfg(cache), det, out, log=quiet, probe_overrides=FAST)
    L.run_detector(cfg(cache), "F3", out, log=quiet, f3_overrides=F3_TINY)
    return out


def _eps(cache):
    e = pd.read_csv(cache / "episodes.csv")
    return e[e.split.isin(["train", "seen_val"])]


# ------------------------------------------------------------------------------------------------ folds and coverage
def test_seven_folds_each_episode_scored_once_per_seed_and_holdouts_inside_training_tasks(cache, run_root):
    eps = _eps(cache).set_index("trajectory_id")
    for det in ("L02", "L04", "avg", "F3"):
        conf = json.loads((run_root / det / "config.json").read_text())
        assert [f["held_out"] for f in conf["folds"]] == SEEN
        for f in conf["folds"]:
            assert f["train_tasks"] == [t for t in SEEN if t != f["held_out"]]
        oof = L.load_oof(run_root / det, log=quiet)
        assert sorted(oof.scores) == [0, 1]
        assert sorted(oof.ids) == sorted(eps.index) and len(set(oof.ids)) == len(eps)   # exactly once per seed
        rows = L.load_rows(run_root / det)
        assert len(rows) == 7 * 2 and all(r["completed"] for r in rows)
        for r in rows:
            hold = r["holdout_trajectory_ids"]
            tasks = set(eps.loc[hold].task_id)
            assert hold and r["held_out_task"] not in tasks and tasks <= set(r["train_tasks"])
            assert set(eps.loc[hold].failure) == {0, 1}                                    # both outcomes
            n_train = (eps.task_id != r["held_out_task"]).sum()
            assert r["n_train_rollouts"] == n_train and abs(len(hold) - 0.15 * n_train) <= 7   # ~15%, per group
            assert r["n_test_rollouts"] == (eps.task_id == r["held_out_task"]).sum()
        assert (run_root / det / "rows.csv").exists()
        assert "holdout_trajectory_ids" not in pd.read_csv(run_root / det / "rows.csv").columns


def test_scores_use_the_b4_horizon(cache, run_root):
    eps = _eps(cache).set_index("trajectory_id")
    for det in ("L02", "F3"):
        d = ds.load_eval_input(run_root / det / "rows" / "task4_seed0.scores.npz")
        want = [min(int(eps.at[t, "length"]), int(eps.at[t, "task_min_step"])) for t in d.trajectory_ids]
        assert list(d.horizons) == want and set(d.task_ids) == {4}
        lengths = [len(s) for s in d.step_scores]
        assert lengths == [int(eps.at[t, "length"]) for t in d.trajectory_ids]   # whole rollouts are scored


def test_per_step_oof_scores_cover_full_rollouts_and_their_max_to_the_horizon_is_the_episode_score(cache, run_root):
    """Per-step OOF scores are saved up to each episode's full length (for early-detection analyses at fractions of
    the B4 horizon); their max over [0, horizon) is the saved episode score, in the fold file and in the OOF table."""
    eps = _eps(cache).set_index("trajectory_id")
    L.aggregate(run_root, reference="L04", bootstrap=0, plot=False, log=quiet)
    table = pd.read_csv(run_root / "oof_episode_scores.csv").set_index(["detector", "seed", "trajectory_id"])
    for det in ("L02", "L04", "avg", "F3"):
        for seed in (0, 1):
            for t in SEEN:
                path = run_root / det / "rows" / f"task{t}_seed{seed}.scores.npz"
                with np.load(path) as z:
                    flat, off, hz, ep_scores = z["step_scores"], z["offsets"], z["horizons"], z["episode_scores"]
                    ids = [str(x) for x in z["trajectory_ids"]]
                    assert flat.dtype == np.float32 and off[-1] == flat.size
                for i, tid in enumerate(ids):
                    steps = flat[off[i]:off[i + 1]]
                    assert len(steps) == int(eps.at[tid, "length"])
                    assert hz[i] == min(int(eps.at[tid, "length"]), int(eps.at[tid, "task_min_step"]))
                    assert float(steps[:hz[i]].max()) == ep_scores[i]
                    assert table.loc[(det, seed, tid), "episode_score"] == pytest.approx(ep_scores[i], abs=1e-12)


def test_rerun_reuses_completed_rows_and_a_fixed_seed_is_deterministic(cache, run_root, tmp_path):
    msgs = []
    assert L.run_detector(cfg(cache), "L02", run_root, log=msgs.append, probe_overrides=FAST) == []
    assert sum("reusing completed row" in m for m in msgs) == 14
    with pytest.raises(ValueError, match="different configuration"):
        L.run_detector(cfg(cache), "L02", run_root, log=quiet)                # locked B6 != the test probe
    L.run_detector(cfg(cache, seeds=(1,)), "L02", tmp_path, log=quiet, probe_overrides=FAST)
    for t in SEEN:
        a = ds.load_eval_input(run_root / "L02" / "rows" / f"task{t}_seed1.scores.npz")
        b = ds.load_eval_input(tmp_path / "L02" / "rows" / f"task{t}_seed1.scores.npz")
        assert a.trajectory_ids == b.trajectory_ids
        assert all(np.array_equal(x, y) for x, y in zip(a.step_scores, b.step_scores))
    # an unfinished row is moved aside and recomputed
    row = tmp_path / "L02" / "rows" / "task4_seed1.json"
    doc = json.loads(row.read_text())
    row.write_text(json.dumps({**doc, "completed": False}))
    computed = L.run_detector(cfg(cache, seeds=(1,)), "L02", tmp_path, log=quiet, probe_overrides=FAST)
    assert [(r["held_out_task"], r["seed"]) for r in computed] == [(4, 1)]
    assert list((tmp_path / "L02" / "rows" / "_discarded").glob("task4_seed1.*.json"))


def test_locked_b6_probe_is_used_and_not_temporary(cache, tmp_path, monkeypatch):
    held = []
    orig = SP._holdout_split

    def spy(recs, frac, seed):
        fit, hold = orig(recs, frac, seed)
        held.append(sorted(r["trajectory_ids"][0] for r in hold))
        return fit, hold

    monkeypatch.setattr(SP, "_holdout_split", spy)
    rows = L.run_detector(cfg(cache, seeds=(0,)), 2, tmp_path, log=quiet)
    assert len(rows) == 7 and not any(r["TEMPORARY"] for r in rows)
    conf = json.loads((tmp_path / "L02" / "config.json").read_text())
    assert conf["probe"] == "framework_mlp" and conf["probe_settings"] == SP.B6_SETTINGS and not conf["temporary"]
    # the probe's own early-stopping holdout (inside fit) is the one recorded in the row
    assert held == [r["holdout_trajectory_ids"] for r in rows]


# ------------------------------------------------------------------------------------------------ no unseen access
@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="permission locks do not apply to root")
def test_full_loto_never_touches_unseen_test_or_the_cache_norm_stats(cache, tmp_path, monkeypatch):
    copy = tmp_path / "v1"
    shutil.copytree(cache, copy)
    locked = sorted((copy / "features").glob("*/unseen_test"))
    assert locked
    for d in locked:
        d.chmod(0)
    real_load, real_open, real_os_open = np.load, builtins.open, os.open
    touched = []

    def guard(p):
        s = str(p)
        if "unseen_test" in s or "norm_stats" in s:
            touched.append(s)
            raise AssertionError(f"LOTO opened {s}")

    monkeypatch.setattr(np, "load", lambda p, *a, **k: (guard(p), real_load(p, *a, **k))[1])
    monkeypatch.setattr(builtins, "open", lambda p, *a, **k: (guard(p), real_open(p, *a, **k))[1])
    monkeypatch.setattr(os, "open", lambda p, *a, **k: (guard(p), real_os_open(p, *a, **k))[1])
    try:
        out = tmp_path / "out"
        for det in ("L04", "avg"):
            L.run_detector(cfg(copy, seeds=(0,)), det, out, log=quiet, probe_overrides=FAST)
        L.run_detector(cfg(copy, seeds=(0,)), "F3", out, log=quiet, f3_overrides=F3_TINY)
        L.aggregate(out, reference="L04", bootstrap=10, plot=False, log=quiet)
        data = L.LotoData(copy, log=quiet)
        with pytest.raises(PermissionError):
            data.read(2, "unseen_test")
        with pytest.raises(PermissionError):
            data.seen.records("unseen_test", 2, "mean", False, "full")
        with pytest.raises(PermissionError):
            data.seen._cache.records("unseen_test", [2])                      # the loader's own allow_unseen lock
    finally:
        monkeypatch.undo()
        for d in locked:
            d.chmod(stat.S_IRWXU)
    assert touched == []
    assert len(pd.read_csv(out / "summary.csv")) == 3


# ------------------------------------------------------------------------------------------------ no held-out leakage
def _perturbed_copy(cache, dst, task):
    shutil.copytree(cache, dst)
    eps = _eps(cache)
    rng = np.random.default_rng(1)
    for split in ("train", "seen_val"):
        for f in sorted((dst / "features" / "mean" / split).glob("L*.npy")):
            a = np.load(f, mmap_mode="r+")
            for ep in eps[(eps.split == split) & (eps.task_id == task)].itertuples():
                a[ep.row_start:ep.row_end] += (3 + rng.standard_normal((ep.length, a.shape[1]))).astype(np.float16)
            a.flush()
            del a
    return dst


def _direct_stats(cache, layer, tasks):
    eps = _eps(cache)
    rows = []
    for split in ("train", "seen_val"):
        a = np.load(cache / "features" / "mean" / split / f"L{layer:02d}.npy").astype(np.float64)
        for ep in eps[(eps.split == split) & eps.task_id.isin(tasks)].itertuples():
            rows.append(a[ep.row_start:ep.row_end])
    x = np.concatenate(rows)
    return x.mean(0), x.std(0), x.shape[0]


def test_fold_stats_are_a_direct_computation_over_the_training_tasks_only(cache):
    data = L.LotoData(cache, log=quiet)
    src = L.LayerSource(data, [2])
    fold = L.Fold(4, tuple(t for t in SEEN if t != 4))
    (mean, std, n), = src.stats(fold)
    m, s, rows = _direct_stats(cache, 2, fold.train_tasks)
    assert n == rows and np.allclose(mean, m, atol=1e-5) and np.allclose(std, s, atol=1e-5)
    m_all, _, _ = _direct_stats(cache, 2, SEEN)                              # with the held-out task: different
    assert not np.allclose(mean, m_all, atol=1e-4)
    z = np.load(cache / "norm_stats" / "mean.npz")                           # the cache's (train-split) statistics
    assert not np.allclose(mean, z["mean"][2], atol=1e-4)
    train, test, _ = src.fold_records(fold)
    eps = _eps(cache).set_index("trajectory_id")
    r = train[3]
    ep = eps.loc[r["trajectory_ids"][0]]
    raw = np.load(cache / "features" / "mean" / ep.split / "L02.npy")[ep.row_start:ep.row_end].astype(np.float32)
    assert np.allclose(r["features"][0, :, 0].numpy(), (raw - mean) / np.maximum(std, 1e-6), atol=1e-6)
    assert r["features"].shape[1] == ep.length                                # training at the full horizon
    assert {x["task_ids"][0] for x in test} == {4} and 4 not in {x["task_ids"][0] for x in train}


def test_perturbing_the_held_out_task_changes_nothing_the_fold_trains_on(cache, tmp_path, monkeypatch):
    task = 4
    fold = L.Fold(task, tuple(t for t in SEEN if t != task))
    pert = _perturbed_copy(cache, tmp_path / "v1", task)
    a, b = L.LotoData(cache, log=quiet), L.LotoData(pert, log=quiet)
    # single layer: statistics, holdout, training records and the trained model's outputs on training episodes
    sa, sb = L.LayerSource(a, [2]), L.LayerSource(b, [2])
    tr_a, te_a, st_a = sa.fold_records(fold)
    tr_b, te_b, st_b = sb.fold_records(fold)
    assert all(np.array_equal(x, y) for p, q in zip(st_a, st_b) for x, y in zip(p[:2], q[:2]))
    assert L.stats_digest(st_a) == L.stats_digest(st_b)
    assert not all(torch.equal(x["features"], y["features"]) for x, y in zip(te_a, te_b))   # perturbation applied
    assert all(torch.equal(x["features"], y["features"]) for x, y in zip(tr_a, tr_b))
    for seed in (0, 1):
        assert L.holdout_ids(tr_a, seed) == L.holdout_ids(tr_b, seed)
        fa = L.fit_b6(tr_a, seed, L.make_probe(FAST))
        fb = L.fit_b6(tr_b, seed, L.make_probe(FAST))
        assert all(np.array_equal(x, y) for x, y in zip(fa.step_scores(tr_a), fb.step_scores(tr_b)))
    # other folds' statistics DO see task 4 (it is a training task there)
    other = L.Fold(1, tuple(t for t in SEEN if t != 1))
    assert not np.array_equal(sa.stats(other)[0][0], sb.stats(other)[0][0])
    # avg pseudo-layer: same fold statistics and training features
    va, vb = L.AvgSource(a, [1, 2, 4], [fold], log=quiet), L.AvgSource(b, [1, 2, 4], [fold], log=quiet)
    ta, _, da = va.fold_records(fold)
    tb, _, db = vb.fold_records(fold)
    assert da == db and all(torch.equal(x["features"], y["features"]) for x, y in zip(ta, tb))
    # F3 through the fusion runner: the trained weights are identical
    from failure_prob import fusion_runner as FR
    states = []
    orig = FR.train_one

    def capture(model, *args, **kw):
        out = orig(model, *args, **kw)
        states.append({k: v.clone() for k, v in model.state_dict().items()})
        return out

    monkeypatch.setattr(FR, "train_one", capture)
    for data, d in ((a, "fa"), (b, "fb")):
        tr, te, _ = L.LayerSource(data, F3_TINY["layers"]).fold_records(fold)
        L.run_f3(tr, te, 0, tmp_path / d, F3_TINY)
    assert len(states) == 2 and all(torch.equal(states[0][k], states[1][k]) for k in states[0])


# ------------------------------------------------------------------------------------------------ avg and F3 paths
def test_avg_is_the_mean_of_fold_zscored_members_not_the_cache_norm_stats(cache):
    data = L.LotoData(cache, log=quiet)
    members = ds.avg_layer_members(data.names)
    assert members == [1, 2, 4]
    folds = L.make_folds(data.tasks)
    avg = L.AvgSource(data, members, folds, log=quiet)
    per_layer = L.LayerSource(data, members)
    for fold in (folds[0], folds[3]):
        tr, te, _ = avg.fold_records(fold)
        tr_k, te_k, _ = per_layer.fold_records(fold)
        for r, rk in zip(tr + te, tr_k + te_k):
            assert r["trajectory_ids"] == rk["trajectory_ids"]
            assert torch.allclose(r["features"][0, :, 0], rk["features"][0].mean(1), atol=1e-5)
    cache_avg = data.seen.avg_records("train", members, "mean", "full")      # the depth sweep's (norm_stats) avg
    tr, _, _ = avg.fold_records(folds[0])
    by_id = {r["trajectory_ids"][0]: r for r in tr}
    r0 = next(r for r in cache_avg if r["trajectory_ids"][0] in by_id)
    assert not torch.allclose(r0["features"], by_id[r0["trajectory_ids"][0]]["features"], atol=1e-3)


def test_f3_runs_the_fusion_runner_with_fold_stats_and_the_fold_holdout(cache, tmp_path, monkeypatch):
    from failure_prob import fusion_runner as FR
    holds, splits_seen = [], []
    orig_hold, orig_run = FR.holdout_split, FR.run

    def hold(recs, frac, seed):
        fit, held = orig_hold(recs, frac, seed)
        holds.append(([r["task_ids"][0] for r in held], sorted(r["trajectory_ids"][0] for r in held),
                      {int(r["labels"].item()) for r in held}))
        return fit, held

    def run(cfg_, splits=None, **kw):
        splits_seen.append((cfg_, splits))
        return orig_run(cfg_, splits=splits, **kw)

    monkeypatch.setattr(FR, "holdout_split", hold)
    monkeypatch.setattr(FR, "run", run)
    rows = L.run_detector(cfg(cache, seeds=(0,)), "F3", tmp_path, log=quiet, f3_overrides=F3_TINY)
    assert len(rows) == 7 and len(holds) == 7 and len(splits_seen) == 7
    data = L.LotoData(cache, log=quiet)
    src = L.LayerSource(data, F3_TINY["layers"])
    for row, (tasks, ids, outcomes), (fr_cfg, splits) in zip(rows, holds, splits_seen):
        fold = L.Fold(row["held_out_task"], tuple(row["train_tasks"]))
        assert row["held_out_task"] not in tasks and set(tasks) <= set(row["train_tasks"]) and outcomes == {0, 1}
        assert ids == row["holdout_trajectory_ids"]
        assert fr_cfg.model == "static_weight_fusion" and fr_cfg.proj_dim == 64 and fr_cfg.layers == [1, 2, 4]
        assert fr_cfg.early_stopping_patience == 2 and not fr_cfg.select_best_epoch and fr_cfg.lr == 3e-4
        want_tr, want_te, _ = src.fold_records(fold, "task_min_step")
        assert [r["trajectory_ids"] for r in splits["train"]] == [r["trajectory_ids"] for r in want_tr]
        assert all(torch.equal(x["features"], y["features"]) for x, y in zip(splits["train"], want_tr))
        assert all(torch.equal(x["features"], y["features"]) for x, y in zip(splits["seen_val"], want_te))
        assert {r["task_ids"][0] for r in splits["seen_val"]} == {fold.held_out}
    conf = json.loads((tmp_path / "F3" / "config.json").read_text())
    assert conf["temporary"] and conf["f3_settings"]["layers"] == [1, 2, 4]
    assert (tmp_path / "F3" / "fusion_runs" / "task4_seed0" / "seed0" / "metrics.json").exists()


def test_f3_defaults_are_the_reported_f3_configuration():
    s = L.F3_SETTINGS
    assert s["model"] == "static_weight_fusion" and s["layers"] == [3, 21, 31] and s["proj_dim"] == 64
    assert (s["lr"], s["dropout"], s["weight_decay"]) == (3e-4, 0.1, 0.0)
    from failure_prob import fusion_runner as FR
    c = L.f3_run_config("x", 0)
    assert {k: getattr(c, k) for k in FR.B6_SETTINGS} == FR.B6_SETTINGS    # the rest is B6
    assert c.evaluator == FR.B4_EVALUATOR and c.horizon == "task_min_step" and c.train_horizon == "full"


# ------------------------------------------------------------------------------------------------ metrics
def _toy(scores, tasks=(1, 1, 1, 1, 2, 2, 2, 2), labels=(1, 1, 0, 0, 1, 0, 1, 0), det="A", seeds=(0,)):
    return L.OOF(det, None, det, False, [f"e{i}" for i in range(len(labels))], np.array(labels), np.array(tasks),
                 {s: np.asarray(scores, float) for s in seeds})


def test_pooled_and_per_task_metrics_on_a_hand_checked_example():
    y = np.array([1, 1, 0, 0, 1, 0, 1, 0])
    s = np.array([0.9, 0.4, 0.6, 0.1, 0.5, 0.45, 0.15, 0.05])
    t = np.array([1, 1, 1, 1, 2, 2, 2, 2])
    m = L.oof_metrics(y, s, t)
    # task 1: pos {.9,.4} vs neg {.6,.1}: 3 of 4 pairs right; task 2: pos {.5,.15} vs neg {.45,.05}: 3 of 4
    assert m["per_task"] == {1: 0.75, 2: 0.75} and m["roc_auc_taskmean"] == 0.75
    # pooled: pos {.9,.4,.5,.15} vs neg {.6,.1,.45,.05}: 4 + 2 + 3 + 2 = 11 of 16 pairs (task 1's .6 outranks .5)
    assert m["roc_auc"] == pytest.approx(11 / 16)
    assert m["tpr_at_5_fpr"] == pytest.approx(0.25)                         # only .9 is above every negative
    b4 = episode_metrics([np.array([0.0, v]) for v in s], y, [2] * len(y), t)  # B4: max over the horizon
    assert all(m[k] == pytest.approx(b4[k]) for k in L.METRICS)
    rng = np.random.default_rng(0)
    from sklearn.metrics import roc_auc_score
    for _ in range(5):
        yy, ss = rng.integers(0, 2, 40), rng.integers(0, 5, 40).astype(float)   # many ties
        assert L.rank_auc(yy, ss) == pytest.approx(roc_auc_score(yy, ss))
    assert L.bootstrap_p_two_sided([-1, 1, 2, 3]) == 0.5 and L.bootstrap_p_two_sided([1, 2]) == 0.0


def test_paired_bootstrap_on_hand_checked_detectors():
    y = np.array([1, 1, 0, 0, 1, 0, 1, 0])
    ref = _toy(1.0 - y, det="REF", seeds=(0, 1))                            # always wrong: AUC 0
    same = _toy(1.0 - y, det="SAME", seeds=(0, 1))
    perfect = _toy(y.astype(float), det="PERFECT", seeds=(0, 1))            # always right: AUC 1
    ev = L.evaluate_oofs([ref, same, perfect], reference="REF", n_boot=200, seed=3)
    p = ev["paired"]
    assert set(p) == {"SAME", "PERFECT"}
    for k in L.PAIRED_METRICS:
        assert p["SAME"][k]["delta"] == 0 and p["SAME"][k]["ci"] == (0.0, 0.0) and p["SAME"][k]["p_two_sided"] == 1
        assert p["PERFECT"][k]["delta"] == 1 and p["PERFECT"][k]["ci"] == (1.0, 1.0)
        assert p["PERFECT"][k]["p_two_sided"] == 0 and p["PERFECT"][k]["n_resamples"] == 200
    # task x outcome strata keep every task's class counts in every resample
    strata = L.make_strata(y, ref.tasks)
    for idx in L.stratified_resamples(strata, 20, seed=0):
        assert sorted(strata[idx]) == sorted(strata)
    assert L.percentile_ci(ev["boots"]["PERFECT"]["roc_auc"], 0.95) == (1.0, 1.0)


def test_aggregate_tables_plot_and_paired_file(cache, run_root):
    written = L.aggregate(run_root, reference="L04", bootstrap=40, log=quiet, plot=True)
    s = pd.read_csv(written["summary"]).set_index("detector")
    assert list(s.index) == ["L02", "L04", "avg", "F3"]
    assert (s.n_episodes == 70).all() and (s.n_seeds == 2).all() and (s.n_tasks == 7).all()
    assert s.TEMPORARY.all() and s.note.str.contains("7 differently trained models").all()
    assert (s.bootstrap_resamples == 40).all() and (s.bootstrap_strata == "task_outcome").all()
    for col in ("roc_auc_ci95_low", "roc_auc_ci95_high", "roc_auc_taskmean_ci95_low", "pr_auc_mean",
                "tpr_at_5_fpr_mean", "roc_auc_seed0", "roc_auc_task4"):
        assert s[col].notna().all(), col
    # pooled and per-task numbers by hand from the saved fold files (B4 over concatenated OOF scores)
    for det in ("L02", "F3"):
        per_seed = []
        for seed in (0, 1):
            parts = [ds.load_eval_input(run_root / det / "rows" / f"task{t}_seed{seed}.scores.npz") for t in SEEN]
            m = episode_metrics([x for d in parts for x in d.step_scores], np.concatenate([d.labels for d in parts]),
                                np.concatenate([d.horizons for d in parts]),
                                np.concatenate([d.task_ids for d in parts]))
            per_seed.append(m)
        assert s.loc[det, "roc_auc_mean"] == pytest.approx(np.mean([m["roc_auc"] for m in per_seed]))
        assert s.loc[det, "roc_auc_std"] == pytest.approx(np.std([m["roc_auc"] for m in per_seed], ddof=1))
        assert s.loc[det, "roc_auc_taskmean_mean"] == pytest.approx(np.mean([m["roc_auc_taskmean"] for m in per_seed]))
        assert s.loc[det, "pr_auc_mean"] == pytest.approx(np.mean([m["pr_auc"] for m in per_seed]))
    t = pd.read_csv(written["per_task"])
    assert len(t) == 4 * 7 and set(t.task_id) == set(SEEN)
    assert (t.groupby("detector").n_episodes.sum() == 70).all()
    row = t[(t.detector == "L02") & (t.task_id == 4)].iloc[0]
    assert row.roc_auc_mean == pytest.approx(s.loc["L02", "roc_auc_task4"])
    one = [L.load_rows(run_root / "L02")[i] for i in range(14)]
    held = [r["heldout_roc_auc"] for r in one if r["held_out_task"] == 4]
    assert row.roc_auc_mean == pytest.approx(np.mean(held))                 # per-task AUC = that fold's AUC
    p = pd.read_csv(written["paired"])
    assert written["paired"].name == "paired_vs_L04.csv"
    assert set(p.detector) == {"L02", "avg", "F3"} and set(p.metric) == {"roc_auc", "roc_auc_taskmean"}
    d = p[(p.detector == "L02") & (p.metric == "roc_auc")].iloc[0]
    assert d.delta == pytest.approx(s.loc["L02", "roc_auc_mean"] - s.loc["L04", "roc_auc_mean"])
    assert d.delta_ci95_low <= d.delta <= d.delta_ci95_high and 0 <= d.p_two_sided <= 1
    e = pd.read_csv(written["oof_episode_scores"])
    assert len(e) == 4 * 2 * 70
    r = pd.read_csv(written["oof_rows"])
    assert len(r) == 4 * 14 and not {"slurm_job_id", "log_path", "holdout_trajectory_ids"} & set(r.columns)
    pytest.importorskip("matplotlib")
    assert written["plot"].exists() and written["plot"].stat().st_size > 0
    assert L.missing(run_root, L.parse_detectors("2,4,avg,F3")) == {}
    assert L.missing(run_root, ["L00"]) == {"L00": ["(not run)"]}


# ------------------------------------------------------------------------------------------------ CLI and Slurm
def test_detector_names_and_parsing():
    names = L.detector_names()
    assert len(names) == 36 and names[0] == "L00" and names[33] == "L33" and names[34:] == ["avg", "F3"]
    assert L.detector_for_index(32) == "L32" and L.detector_for_index(34) == "avg" and L.detector_for_index(35) == "F3"
    assert L.parse_detector("7") == L.parse_detector("L7") == L.parse_detector("L07") == "L07"
    assert L.parse_detector("AVG") == "avg" and L.parse_detector("f3") == "F3"
    assert L.parse_detectors("0-2,avg,F3,2") == ["L00", "L01", "L02", "avg", "F3"]
    with pytest.raises(ValueError):
        L.detector_for_index(36)
    with pytest.raises(ValueError):
        L.parse_detector("F4")


def _bash():
    return shutil.which("bash")


def _env(**kw):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM_", "LOTO_"))}
    env.pop("PYTHONDONTWRITEBYTECODE", None)                                 # the job must set it itself
    return {**env, **kw}


def test_slurm_files_parse_refuse_outside_slurm_and_hold_no_personal_paths(tmp_path):
    text = (SLURM_DIR / "loto.slurm").read_text()
    assert "#SBATCH --array=0-35%6" in text.splitlines()
    assert "PYTHONDONTWRITEBYTECODE=1" in text and "LOTO_PYTHON" in text
    for name in ("loto.slurm", "submit_loto.sh"):
        body = (SLURM_DIR / name).read_text()
        assert subprocess.run([_bash(), "-n", str(SLURM_DIR / name)]).returncode == 0
        assert "#SBATCH --account" not in body and "/scratch1" not in body and "/project2" not in body
        assert "$USER" not in body and "id -un" not in body                  # no per-user default paths
    for f in (REPO / "failure_prob" / "engine" / "loto.py", REPO / "scripts" / "loto.py", REPO / "docs" / "loto.md"):
        body = f.read_text()
        assert "/scratch1" not in body and "/project2" not in body
    r = subprocess.run([_bash(), str(SLURM_DIR / "loto.slurm")], env=_env(), capture_output=True, text=True,
                       cwd=tmp_path)
    assert r.returncode != 0 and "never run this on a login node" in r.stderr


def test_slurm_job_needs_loto_python_and_refuses_avg_without_enough_memory(cache, tmp_path):
    base = dict(SLURM_JOB_ID="1", SLURM_ARRAY_JOB_ID="9", SLURM_SUBMIT_DIR=str(REPO), SLURM_CPUS_PER_TASK="1",
                LOTO_CACHE_DIR=str(cache), LOTO_OUT=str(tmp_path / "out"), TMPDIR=str(tmp_path))
    r = subprocess.run([_bash(), str(SLURM_DIR / "loto.slurm")], env=_env(**base, SLURM_ARRAY_TASK_ID="2"),
                       capture_output=True, text=True, timeout=120)
    assert r.returncode != 0 and "set LOTO_PYTHON" in r.stdout + r.stderr
    r = subprocess.run([_bash(), str(SLURM_DIR / "loto.slurm")],
                       env=_env(**base, LOTO_PYTHON=sys.executable, SLURM_ARRAY_TASK_ID="34",
                                SLURM_MEM_PER_NODE="10240"), capture_output=True, text=True, timeout=120)
    assert r.returncode != 0 and "needs about 28 GB" in r.stdout + r.stderr and not (tmp_path / "out").exists()


def test_slurm_task_and_aggregate_end_to_end(cache, tmp_path):
    """loto.slurm with a fake Slurm environment: the locked B6 probe for one layer and seed, rerun, aggregate."""
    base = dict(SLURM_JOB_ID="1", SLURM_ARRAY_JOB_ID="9", SLURM_SUBMIT_DIR=str(REPO), SLURM_CPUS_PER_TASK="1",
                LOTO_PYTHON=sys.executable, LOTO_CACHE_DIR=str(cache), LOTO_OUT=str(tmp_path / "out"),
                LOTO_SEEDS="0", TMPDIR=str(tmp_path), PYTHONPATH=str(REPO))
    for _ in range(2):
        r = subprocess.run([_bash(), str(SLURM_DIR / "loto.slurm")], env=_env(**base, SLURM_ARRAY_TASK_ID="4"),
                           capture_output=True, text=True, timeout=900)
        assert r.returncode == 0, r.stdout + r.stderr
        assert "PYTHONDONTWRITEBYTECODE=1" in r.stdout and "detector 4 done" in r.stdout
        assert "logging to node-local" in r.stdout
    assert r.stdout.count("reusing completed row") == 7
    r = subprocess.run([_bash(), str(SLURM_DIR / "loto.slurm")],
                       env=_env(**base, SLURM_ARRAY_TASK_ID="0", LOTO_MODE="aggregate", LOTO_EXPECT="4",
                                LOTO_BOOTSTRAP="20"), capture_output=True, text=True, timeout=600)
    assert r.returncode in (0, 3), r.stdout + r.stderr
    assert "all expected detectors complete" in r.stdout
    s = pd.read_csv(tmp_path / "out" / "summary.csv")
    assert list(s.detector) == ["L04"] and not s.TEMPORARY.any() and s.n_seeds.iloc[0] == 1
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "loto.py"), "aggregate", "--out", str(tmp_path / "out"),
                        "--bootstrap", "0", "--no-plot", "--expect", "4,avg"], capture_output=True, text=True,
                       env=_env(PYTHONPATH=str(REPO)), timeout=300)
    assert r.returncode == 4 and "MISSING: avg: (not run)" in r.stdout


def test_cli_detectors_and_argument_errors(tmp_path):
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "loto.py"), "detectors"], capture_output=True,
                       text=True, env=_env(PYTHONPATH=str(REPO)))
    assert r.returncode == 0 and "34 avg" in r.stdout and "35 F3" in r.stdout and "32 L32" in r.stdout
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "loto.py"), "run", "--array-index", "40", "--cache",
                        str(tmp_path), "--out", str(tmp_path)], capture_output=True, text=True,
                       env=_env(PYTHONPATH=str(REPO)))
    assert r.returncode == 2 and "outside 0..35" in r.stderr


def test_submit_script_throttles_sizes_avg_and_f3_and_chains_the_aggregate(tmp_path):
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "sbatch").write_text('#!/bin/bash\necho "$*" >> "$SBATCH_LOG"\n'
                                 'n=$(wc -l < "$SBATCH_LOG"); echo "$((5000 + n));cluster"\n')
    (fake / "sbatch").chmod(0o755)
    env = _env(PATH=f"{fake}:{os.environ['PATH']}", SBATCH_LOG=str(tmp_path / "calls"), LOTO_PYTHON="py",
               LOTO_CACHE_DIR="c", LOTO_OUT="o")
    script = str(SLURM_DIR / "submit_loto.sh")
    r = subprocess.run([_bash(), script, "--account", "acct", "--exclude", "nA,nB"], env=env, capture_output=True,
                       text=True, cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    layers, avg, f3, agg = (tmp_path / "calls").read_text().splitlines()
    assert "--array=0-33%6" in layers and "--account=acct" in layers and "--exclude=nA,nB" in layers
    assert "--array=34" in avg and "--mem=32G" in avg and "--time=03:00:00" in avg
    assert "--array=35" in f3 and "--mem=24G" in f3 and "--time=08:00:00" in f3
    assert "LOTO_MODE=aggregate" in agg and "--dependency=afterany:5001:5002:5003" in agg
    assert all(c.endswith("scripts/carc/loto.slurm") for c in (layers, avg, f3, agg))
    r = subprocess.run([_bash(), script, "--account", "acct", "--detectors", "31-32", "--max-parallel", "3",
                        "--dry-run"], env=env, capture_output=True, text=True)
    assert r.returncode == 0 and "--array=31-32%3" in r.stdout and "--array=34" not in r.stdout
    assert len((tmp_path / "calls").read_text().splitlines()) == 4                 # dry run submitted nothing
    r = subprocess.run([_bash(), script, "--detectors", "0-1"], env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "--account is required" in r.stderr
