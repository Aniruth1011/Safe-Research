"""EM+L (W1 LOTO second pass) on synthetic caches only: nested inner selection isolation, the tie rule, EMLscore's
training-fold score statistics, EMLF3's layers / fold statistics / holdout, no unseen_test access, aggregation,
resumability, CLI and Slurm. CPU only. Every number here is synthetic.

The synthetic cache has 5 layers, so the tests use the candidate sets EM = {1, 2}, LATE = {3, 4} (TEMPORARY) and a
short probe; the locked sets {1..20} / {27..33} and B6 are checked separately."""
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
from failure_prob.engine import loto_emL as E
from synthetic_cache import make_synthetic_cache

AVG_NAMES = ["emb", "block01", "block02", "block03_postnorm", "block03_prenorm"]
SEEN = [1, 2, 4, 6, 7, 8, 9]
EM, LATE = (1, 2), (3, 4)                               # TEMPORARY candidate sets (tests only)
FAST = {"epochs": 8}                                    # TEMPORARY probe (tests only)
F3_TINY = {"epochs": 3, "early_stopping_patience": 2}   # TEMPORARY F3 (tests only); layers come from the selection
REPO = ds.REPO_ROOT
SLURM_DIR = REPO / "scripts" / "carc"
quiet = lambda m: None  # noqa: E731


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    c = make_synthetic_cache(tmp_path_factory.mktemp("eml_cache") / "v1", n_layers=5, dim=8, signal_layer=2,
                             layer_names=AVG_NAMES, pools=("mean",), episodes_per_task=10)
    assert (c / "features" / "mean" / "unseen_test" / "L02.npy").exists()
    return c


def cfg(cache, seeds=(0, 1)):
    return L.LotoConfig(cache_dir=str(cache), seeds=tuple(seeds))


def run_eml(cache, out, seeds, base=None, log=quiet):
    c = cfg(cache, seeds)
    for layer in EM + LATE:
        E.run_inner_layer(c, layer, out, log=log, probe_overrides=FAST)
    E.run_selection(out, seeds, EM, LATE, log=log)
    E.run_combiner(c, L.EMLF3, out, log=log, f3_overrides=F3_TINY)
    E.run_combiner(c, L.EMLSCORE, out, log=log, probe_overrides=FAST, base_out=base)


@pytest.fixture(scope="module")
def roots(cache, tmp_path_factory):
    """(first-pass LOTO folder with L01-L04, EM+L folder with inner/selection/EMLF3/EMLscore), seeds 0 and 1."""
    base = tmp_path_factory.mktemp("eml_base")
    for det in ("L01", "L02", "L03", "L04"):
        L.run_detector(cfg(cache), det, base, log=quiet, probe_overrides=FAST)
    out = tmp_path_factory.mktemp("eml_out")
    run_eml(cache, out, (0, 1), base)
    return base, out


def _eps(cache):
    e = pd.read_csv(cache / "episodes.csv")
    return e[e.split.isin(["train", "seen_val"])]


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


# ------------------------------------------------------------------------------------------------ rules and indices
def test_pre_registered_candidates_indices_and_detector_names():
    assert E.EM_LAYERS == tuple(range(1, 21)) and E.LATE_LAYERS == tuple(range(27, 34))
    assert len(E.CANDIDATES) == 27 and E.candidate_for_index(0) == 1 and E.candidate_for_index(19) == 20
    assert E.candidate_for_index(20) == 27 and E.candidate_for_index(26) == 33
    assert E.combiner_for_index(0) == "EMLF3" and E.combiner_for_index(1) == "EMLscore"
    for bad in (-1, 27):
        with pytest.raises(ValueError):
            E.candidate_for_index(bad)
    with pytest.raises(ValueError):
        E.combiner_for_index(2)
    assert L.parse_detector("emlf3") == "EMLF3" and L.parse_detector("EMLSCORE") == "EMLscore"
    assert L.parse_detectors("EMLF3,EMLscore,32") == ["EMLF3", "EMLscore", "L32"]
    assert L.detector_names()[34:] == ["avg", "F3"] and len(L.detector_names()) == 36   # first-pass array unchanged
    assert E.TIE_TOLERANCE == 0.001


def test_selection_rule_ties_within_a_tenth_of_a_point_go_to_the_later_layer():
    assert E.choose_layer({5: 0.800, 7: 0.700}) == 5
    assert E.choose_layer({5: 0.800, 7: 0.799}) == 7                  # exactly 0.1 pp below: tied -> later
    assert E.choose_layer({5: 0.800, 7: 0.7995, 9: 0.7989}) == 7      # 9 is 0.11 pp below: not tied
    assert E.choose_layer({5: 0.7990, 7: 0.8000}) == 7
    assert E.choose_layer({12: 0.81, 3: 0.8095}) == 12                # the later of the tied layers, not the last key
    assert E.choose_layer({1: 0.75, 2: float("nan"), 3: 0.7}) == 1    # NaN is not eligible
    with pytest.raises(ValueError):
        E.choose_layer({1: float("nan")})


# ------------------------------------------------------------------------------------------------ records
def test_task_records_equal_fold_records_and_never_build_other_tasks(cache, monkeypatch):
    data = L.LotoData(cache, log=quiet)
    src = L.LayerSource(data, [2, 3])
    fold = L.Fold(4, tuple(t for t in SEEN if t != 4))
    tr, te, st = src.fold_records(fold)
    tr2, te2, st2 = E.task_records(src, fold.train_tasks, (4,))
    assert L.stats_digest(st) == L.stats_digest(st2)
    assert [r["trajectory_ids"] for r in tr] == [r["trajectory_ids"] for r in tr2]
    assert all(torch.equal(a["features"], b["features"]) for a, b in zip(tr + te, tr2 + te2[4]))
    built = []
    orig = L._record
    monkeypatch.setattr(L, "_record", lambda x, ep: (built.append(int(ep.task_id)), orig(x, ep))[1])
    E.task_records(src, (1, 2, 6), (8,))
    assert set(built) == {1, 2, 6, 8}
    with pytest.raises(ValueError, match="overlap"):
        E.task_records(src, (1, 2), (2,))


# ------------------------------------------------------------------------------------------------ nested isolation
def test_inner_pair_models_exclude_both_tasks_from_training_statistics_and_holdout(cache, roots):
    _, out = roots
    eps = _eps(cache).set_index("trajectory_id")
    data = L.LotoData(cache, log=quiet)
    sums = L.task_sums(data.episodes, data.read_layer(2))
    rows = [json.loads(p.read_text()) for p in sorted((E.inner_layer_dir(out, 2) / "rows").glob("excl*.json"))]
    assert len(rows) == 21 * 2
    for r in rows:
        a, b = r["excluded_tasks"]
        assert r["train_tasks"] == [t for t in SEEN if t not in (a, b)] and r["completed"]
        hold = set(eps.loc[r["holdout_trajectory_ids"]].task_id)
        assert hold and hold <= set(r["train_tasks"]) and not hold & {a, b}
        assert r["n_train_rollouts"] == eps.task_id.isin(r["train_tasks"]).sum()
        assert r["inner_stats_digest"] == L.stats_digest([L.fold_stats(sums, r["train_tasks"])])
        d = ds.load_eval_input(ds.scores_path(E.pair_row_path(E.inner_layer_dir(out, 2), (a, b), r["seed"])))
        assert set(d.task_ids) == {a, b} and len(d.trajectory_ids) == eps.task_id.isin([a, b]).sum()
        assert [len(s) for s in d.step_scores] == [int(eps.at[t, "length"]) for t in d.trajectory_ids]


def test_shared_pair_models_equal_the_unshared_nested_definition(cache, roots, monkeypatch):
    """Production (one model per pair {k, j}) == the reference that builds only fold k's 6 training tasks; the
    reference never builds a record of the outer held-out task."""
    _, out = roots
    data = L.LotoData(cache, log=quiet)
    src = L.LayerSource(data, [2])
    built = []
    orig = L._record
    monkeypatch.setattr(L, "_record", lambda x, ep: (built.append(int(ep.task_id)), orig(x, ep))[1])
    for k, seed in ((4, 0), (9, 1)):
        fold = L.Fold(k, tuple(t for t in SEEN if t != k))
        built.clear()
        direct = E.inner_fold_direct(src, fold, seed, L.make_probe(FAST))
        assert k not in built and set(built) == set(fold.train_tasks)
        shared = E.inner_oof(E.inner_layer_dir(out, 2), k, seed)
        assert shared.trajectory_ids == direct.trajectory_ids and k not in set(shared.task_ids)
        assert len(shared.trajectory_ids) == _eps(cache).task_id.isin(fold.train_tasks).sum()
        assert all(np.array_equal(a, b) for a, b in zip(shared.step_scores, direct.step_scores))
        assert np.array_equal(shared.labels, direct.labels) and np.array_equal(shared.horizons, direct.horizons)


def test_perturbing_the_outer_held_out_task_changes_neither_its_inner_table_nor_its_chosen_layers(cache, roots,
                                                                                                  tmp_path):
    _, out = roots
    task = 4
    pert = _perturbed_copy(cache, tmp_path / "v1", task)
    out2 = tmp_path / "out"
    for layer in EM + LATE:
        E.run_inner_layer(cfg(pert, (0,)), layer, out2, log=quiet, probe_overrides=FAST)
    a = E.compute_selection(out, (0,), EM, LATE)
    b = E.compute_selection(out2, (0,), EM, LATE)
    fa = next(f for f in a["folds"] if f["held_out"] == task)
    fb = next(f for f in b["folds"] if f["held_out"] == task)
    assert fa == fb                                   # every candidate's inner AUC, both chosen layers
    for layer in EM + LATE:
        ra = [r for r in E.inner_auc_rows(E.inner_layer_dir(out, layer), (0,)) if r["outer_held_out"] == task]
        rb = [r for r in E.inner_auc_rows(E.inner_layer_dir(out2, layer), (0,)) if r["outer_held_out"] == task]
        assert ra == rb
    # the perturbation is real: folds where task 4 is an inner task do change
    others = [(f, g) for f, g in zip(a["folds"], b["folds"]) if f["held_out"] != task]
    assert any(f["inner_roc_auc"] != g["inner_roc_auc"] for f, g in others)


# ------------------------------------------------------------------------------------------------ selection
def test_selection_files_follow_the_rule_and_the_inner_tables(roots):
    _, out = roots
    doc = E.load_selection(out)
    assert doc["temporary"] and doc["em_candidates"] == list(EM) and doc["late_candidates"] == list(LATE)
    assert [f["held_out"] for f in doc["folds"]] == SEEN and doc["seeds"] == [0, 1]
    tables = {l: pd.read_csv(E.inner_layer_dir(out, l) / "inner_auc.csv") for l in EM + LATE}
    for f in doc["folds"]:
        for l in EM + LATE:
            t = tables[l][tables[l].outer_held_out == f["held_out"]]
            assert len(t) == 2 and t.complete.all() and (t.n_episodes == 60).all()   # 6 inner tasks x 10 episodes
            assert f["inner_roc_auc"][f"L{l:02d}"] == pytest.approx(t.inner_roc_auc.mean(), abs=1e-12)
        assert f["em_layer"] == E.choose_layer({l: f["inner_roc_auc"][f"L{l:02d}"] for l in EM})
        assert f["late_layer"] == E.choose_layer({l: f["inner_roc_auc"][f"L{l:02d}"] for l in LATE})
    sel = pd.read_csv(out / "selection" / "selection.csv")
    long = pd.read_csv(out / "selection" / "inner_table.csv")
    assert len(sel) == 7 and len(long) == 7 * 4 and long.groupby("held_out_task").chosen.sum().eq(2).all()
    with pytest.raises(E.Incomplete) as e:                                  # seed 2 was never run
        E.compute_selection(out, (0, 1, 2), EM, LATE)
    assert set(e.value.missing) == set(EM + LATE)
    with pytest.raises(E.Incomplete) as e:                                  # the locked sets: L05.. not run
        E.compute_selection(out, (0, 1))
    assert 5 in e.value.missing and e.value.missing[5] == ["(not run)"]


# ------------------------------------------------------------------------------------------------ EMLscore
def test_emlscore_combines_train_zscored_probe_scores_and_its_episode_score_is_the_max_to_the_horizon(cache, roots):
    _, out = roots
    eps = _eps(cache).set_index("trajectory_id")
    det = out / L.EMLSCORE
    sel = {f["held_out"]: f for f in E.load_selection(out)["folds"]}
    rows = L.load_rows(det)
    assert len(rows) == 14 and all(r["TEMPORARY"] for r in rows)
    for r in rows:
        k, seed = r["held_out_task"], r["seed"]
        assert r["layers"] == [sel[k]["em_layer"], sel[k]["late_layer"]]
        assert json.loads(r["inner_selection"])["inner_roc_auc"] == sel[k]["inner_roc_auc"]
        comps = json.loads(r["components"])
        parts = []
        for l in r["layers"]:
            c = E.load_component(E.component_path(det, k, seed, l))
            train_tasks = {int(eps.at[t, "task_id"]) for t in c["train_trajectory_ids"]}
            assert train_tasks == set(r["train_tasks"]) and k not in train_tasks
            assert sorted(c["train_trajectory_ids"]) == sorted(eps.index[eps.task_id != k])   # every training ep
            assert [len(s) for s in c["train_scores"]] == [int(eps.at[t, "length"]) for t in c["train_trajectory_ids"]]
            m, s = E.score_stats(c["train_scores"])                           # from the saved training scores
            assert (m, s) == (float(c["score_mean"]), float(c["score_std"]))
            assert comps[f"L{l:02d}"]["score_mean"] == m and comps[f"L{l:02d}"]["score_std"] == s
            parts.append((c["heldout_scores"], m, s))
        d = ds.load_eval_input(ds.scores_path(L.row_path(det, k, seed)))
        want = E.combine_scores(parts)
        assert all(np.allclose(a, b, atol=1e-6) for a, b in zip(d.step_scores, want))
        assert [len(x) for x in d.step_scores] == [int(eps.at[t, "length"]) for t in d.trajectory_ids]
        with np.load(ds.scores_path(L.row_path(det, k, seed))) as z:
            ep = z["episode_scores"]
        for i, x in enumerate(d.step_scores):
            assert float(x[:d.horizons[i]].max()) == ep[i]


def test_emlscore_statistics_come_from_the_training_fold_only(cache, tmp_path):
    task = 4
    fold = L.Fold(task, tuple(t for t in SEEN if t != task))
    pert = _perturbed_copy(cache, tmp_path / "v1", task)
    probe = L.make_probe(FAST)
    ca = E._emlscore_component(L.LayerSource(L.LotoData(cache, log=quiet), [2]), fold, 0, probe)
    cb = E._emlscore_component(L.LayerSource(L.LotoData(pert, log=quiet), [2]), fold, 0, probe)
    assert (ca["mean"], ca["std"]) == (cb["mean"], cb["std"])
    assert all(np.array_equal(x, y) for x, y in zip(ca["train_scores"], cb["train_scores"]))
    assert ca["heldout_ids"] == cb["heldout_ids"]
    assert not all(np.array_equal(x, y) for x, y in zip(ca["heldout_scores"], cb["heldout_scores"]))
    assert E.combine_scores([([np.array([1.0, 3.0])], 1.0, 2.0), ([np.array([0.0, 0.0])], -1.0, 0.0)])[0].tolist() \
        == [0.5 * (0.0 + 1e6), 0.5 * (1.0 + 1e6)]                          # std floored at 1e-6


def test_emlscore_retrained_probes_reproduce_the_first_pass_layer_detectors(roots):
    """The first pass saved no models or training-episode scores, so EMLscore retrains; with the same settings,
    seed and fold statistics its per-layer probes give exactly the first pass's held-out scores (config digest and
    fold-stat digest verified first)."""
    _, out = roots
    for r in L.load_rows(out / L.EMLSCORE):
        for name, c in json.loads(r["components"]).items():
            b = c["base_check"]
            assert b["available"] and b["config_match"] and b["fold_stats_digest_match"], (name, b)
            assert b["identical"] and b["max_abs_diff"] == 0.0


# ------------------------------------------------------------------------------------------------ EMLF3
def test_emlf3_gets_exactly_the_selected_layers_fold_statistics_and_fold_holdout(cache, roots, tmp_path, monkeypatch):
    from failure_prob import fusion_runner as FR
    _, out = roots
    out2 = tmp_path / "out"
    shutil.copytree(out / "selection", out2 / "selection")
    # vary the layers across folds (as a real selection may), so per-fold layers and the layer cache are exercised
    doc = E.load_selection(out2)
    for i, f in enumerate(doc["folds"]):
        f["em_layer"], f["late_layer"] = EM[i % 2], LATE[(i // 2) % 2]
    doc["digest"] = E._digest({k: v for k, v in doc.items() if k != "digest"})
    (out2 / "selection" / "selection.json").write_text(json.dumps(doc))
    holds, seen = [], []
    orig_hold, orig_run = FR.holdout_split, FR.run

    def hold(recs, frac, seed):
        fit, held = orig_hold(recs, frac, seed)
        holds.append(sorted(r["trajectory_ids"][0] for r in held))
        return fit, held

    def run(cfg_, splits=None, **kw):
        seen.append((cfg_, splits))
        return orig_run(cfg_, splits=splits, **kw)

    monkeypatch.setattr(FR, "holdout_split", hold)
    monkeypatch.setattr(FR, "run", run)
    rows = E.run_combiner(cfg(cache, (0,)), "EMLF3", out2, log=quiet, f3_overrides=F3_TINY)
    assert len(rows) == 7 == len(seen) == len(holds)
    sel = {f["held_out"]: f for f in E.load_selection(out2)["folds"]}
    assert len({(f["em_layer"], f["late_layer"]) for f in sel.values()}) == 4
    data = L.LotoData(cache, log=quiet)
    for row, (fr_cfg, splits), held in zip(rows, seen, holds):
        k = row["held_out_task"]
        layers = [sel[k]["em_layer"], sel[k]["late_layer"]]
        assert fr_cfg.layers == layers == row["layers"]
        assert fr_cfg.model == "static_weight_fusion" and fr_cfg.proj_dim == 64 and fr_cfg.lr == 3e-4
        assert fr_cfg.dropout == 0.1 and fr_cfg.weight_decay == 0.0 and not fr_cfg.select_best_epoch
        fold = L.Fold(k, tuple(row["train_tasks"]))
        want_tr, want_te, stats = L.LayerSource(data, layers).fold_records(fold, "task_min_step")
        assert row["fold_stats_digest"] == L.stats_digest(stats)
        assert all(torch.equal(x["features"], y["features"]) for x, y in zip(splits["train"], want_tr))
        assert all(torch.equal(x["features"], y["features"]) for x, y in zip(splits["seen_val"], want_te))
        assert {r["task_ids"][0] for r in splits["seen_val"]} == {k} and k not in {r["task_ids"][0] for r in splits["train"]}
        assert held == row["holdout_trajectory_ids"]
        assert (out2 / "EMLF3" / "fusion_runs" / f"task{k}_seed0" / "seed0" / "metrics.json").exists()
    conf = json.loads((out2 / "EMLF3" / "config.json").read_text())
    assert conf["temporary"] and conf["selected_layers"] == {str(k): [f["em_layer"], f["late_layer"]]
                                                             for k, f in sel.items()}
    other = tmp_path / "other"
    shutil.copytree(out / "selection", other / "selection")
    with pytest.raises(ValueError, match="layers from the selection"):
        E.run_combiner(cfg(cache, (0,)), "EMLF3", other, log=quiet, f3_overrides={"layers": [1, 2]})


def test_eml_rows_have_the_loto_row_format(roots):
    _, out = roots
    ref = L.load_rows(roots[0] / "L02")[0]
    for det in ("EMLF3", "EMLscore"):
        rows = L.load_rows(out / det)
        assert len(rows) == 14 and all(L.check_row(L.row_path(out / det, r["held_out_task"], r["seed"]), det,
                                                   r["held_out_task"], r["seed"])[0] for r in rows)
        assert set(ref) - {"layer"} <= set(rows[0])
        assert all(r["em_layer"] in EM and r["late_layer"] in LATE for r in rows)
        assert (out / det / "rows.csv").exists()


# ------------------------------------------------------------------------------------------------ aggregate
def test_aggregate_handles_the_new_detectors_next_to_the_first_pass(cache, roots):
    base, out = roots
    before = sorted(p.name for p in base.iterdir())
    extra = [base / d for d in ("L01", "L02", "L03", "L04")]
    written = L.aggregate(out, reference="L04", bootstrap=20, log=quiet, plot=True, extra_dirs=extra)
    assert sorted(p.name for p in base.iterdir()) == before                 # the first-pass folder is only read
    s = pd.read_csv(written["summary"]).set_index("detector")
    assert list(s.index) == ["L01", "L02", "L03", "L04", "EMLF3", "EMLscore"]
    assert (s.n_episodes == 70).all() and (s.n_seeds == 2).all() and s.TEMPORARY.all()
    assert s.loc[["EMLF3", "EMLscore"], "roc_auc_ci95_low"].notna().all()
    oof = L.load_oof(out / "EMLscore", log=quiet)
    want = np.mean([L.oof_metrics(oof.labels, sc, oof.tasks)["roc_auc"] for sc in oof.scores.values()])
    assert s.loc["EMLscore", "roc_auc_mean"] == pytest.approx(want)
    t = pd.read_csv(written["per_task"])
    assert set(t.detector) >= {"EMLF3", "EMLscore"} and len(t) == 6 * 7
    p = pd.read_csv(written["paired"])
    assert {"EMLF3", "EMLscore"} <= set(p.detector) and written["paired"].name == "paired_vs_L04.csv"
    e = pd.read_csv(written["oof_episode_scores"])
    assert len(e[e.detector == "EMLF3"]) == 2 * 70
    assert L.missing(out, L.parse_detectors("EMLF3,EMLscore")) == {}
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "loto.py"), "aggregate", "--out", str(out),
                        "--base-out", str(base), "--reference", "L04", "--bootstrap", "0", "--no-plot",
                        "--expect", "EMLF3,EMLscore"], capture_output=True, text=True, env=_env(PYTHONPATH=str(REPO)),
                       timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "including 4 detector folder(s)" in r.stdout and "all expected detectors complete" in r.stdout


# ------------------------------------------------------------------------------------------------ resumability
def test_reruns_reuse_completed_work_and_refuse_a_different_configuration(cache, roots, tmp_path):
    _, out = roots
    msgs = []
    assert E.run_inner_layer(cfg(cache), 1, out, log=msgs.append, probe_overrides=FAST) == []
    assert sum("reusing completed row" in m for m in msgs) == 42
    msgs.clear()
    assert E.run_combiner(cfg(cache), "EMLscore", out, log=msgs.append, probe_overrides=FAST) == []
    assert sum("reusing completed row" in m for m in msgs) == 14
    with pytest.raises(ValueError, match="different configuration"):
        E.run_inner_layer(cfg(cache), 1, out, log=quiet)                     # locked B6 != the test probe
    with pytest.raises(ValueError, match="different configuration"):
        E.run_combiner(cfg(cache), "EMLscore", out, log=quiet)
    # a copy with an unfinished row: only that row is recomputed
    out2 = tmp_path / "out"
    shutil.copytree(out / "selection", out2 / "selection")
    shutil.copytree(out / "EMLscore", out2 / "EMLscore")
    row = L.row_path(out2 / "EMLscore", 4, 1)
    row.write_text(json.dumps({**json.loads(row.read_text()), "completed": False}))
    done = E.run_combiner(cfg(cache), "EMLscore", out2, log=quiet, probe_overrides=FAST)
    assert [(r["held_out_task"], r["seed"]) for r in done] == [(4, 1)]
    assert list((out2 / "EMLscore" / "rows" / "_discarded").glob("task4_seed1.*.json"))
    a = ds.load_eval_input(ds.scores_path(L.row_path(out / "EMLscore", 4, 1)))
    b = ds.load_eval_input(ds.scores_path(row))
    assert all(np.array_equal(x, y) for x, y in zip(a.step_scores, b.step_scores))   # deterministic
    # a different selection is a different configuration
    sel_path = out2 / "selection" / "selection.json"
    doc = json.loads(sel_path.read_text())
    f = doc["folds"][0]
    f["em_layer"] = [l for l in EM if l != f["em_layer"]][0]
    sel_path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="does not match its digest"):
        E.run_combiner(cfg(cache), "EMLscore", out2, log=quiet, probe_overrides=FAST)
    doc["digest"] = E._digest({k: v for k, v in doc.items() if k != "digest"})
    sel_path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="different configuration"):
        E.run_combiner(cfg(cache), "EMLscore", out2, log=quiet, probe_overrides=FAST)
    with pytest.raises(FileNotFoundError, match="eml-select"):
        E.run_combiner(cfg(cache), "EMLF3", tmp_path / "empty", log=quiet, f3_overrides=F3_TINY)


# ------------------------------------------------------------------------------------------------ no unseen access
@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="permission locks do not apply to root")
def test_full_eml_run_never_touches_unseen_test_or_the_cache_norm_stats(cache, tmp_path, monkeypatch):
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
            raise AssertionError(f"EM+L opened {s}")

    monkeypatch.setattr(np, "load", lambda p, *a, **k: (guard(p), real_load(p, *a, **k))[1])
    monkeypatch.setattr(builtins, "open", lambda p, *a, **k: (guard(p), real_open(p, *a, **k))[1])
    monkeypatch.setattr(os, "open", lambda p, *a, **k: (guard(p), real_os_open(p, *a, **k))[1])
    try:
        base, out = tmp_path / "base", tmp_path / "out"
        L.run_detector(cfg(copy, (0,)), "L04", base, log=quiet, probe_overrides=FAST)
        run_eml(copy, out, (0,), base)
        L.aggregate(out, reference="L04", bootstrap=10, plot=False, log=quiet, extra_dirs=[base / "L04"])
    finally:
        monkeypatch.undo()
        for d in locked:
            d.chmod(stat.S_IRWXU)
    assert touched == []
    assert list(pd.read_csv(out / "summary.csv").detector) == ["L04", "EMLF3", "EMLscore"]


# ------------------------------------------------------------------------------------------------ CLI and Slurm
def _bash():
    return shutil.which("bash")


def _env(**kw):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM_", "LOTO_"))}
    env.pop("PYTHONDONTWRITEBYTECODE", None)
    return {**env, **kw}


def test_cli_candidates_and_argument_errors(cache, tmp_path):
    py = [sys.executable, str(REPO / "scripts" / "loto.py")]
    r = subprocess.run(py + ["eml-candidates"], capture_output=True, text=True, env=_env(PYTHONPATH=str(REPO)))
    assert r.returncode == 0 and "inner 0 L01 EM" in r.stdout and "inner 26 L33 LATE" in r.stdout
    assert "run 0 EMLF3" in r.stdout and "run 1 EMLscore" in r.stdout
    r = subprocess.run(py + ["eml-inner", "--layer", "25", "--cache", str(cache), "--out", str(tmp_path)],
                       capture_output=True, text=True, env=_env(PYTHONPATH=str(REPO)))
    assert r.returncode == 2 and "not an EM+L candidate" in r.stderr
    r = subprocess.run(py + ["eml-run", "--array-index", "2", "--cache", str(cache), "--out", str(tmp_path)],
                       capture_output=True, text=True, env=_env(PYTHONPATH=str(REPO)))
    assert r.returncode == 2 and "outside 0..1" in r.stderr
    r = subprocess.run(py + ["eml-run", "--combiner", "EMLscore", "--cache", str(cache), "--out", str(tmp_path)],
                       capture_output=True, text=True, env=_env(PYTHONPATH=str(REPO)), timeout=300)
    assert r.returncode == 2 and "eml-select" in r.stdout


def test_slurm_files_parse_refuse_outside_slurm_and_hold_no_personal_paths(tmp_path):
    for name in ("loto_emL.slurm", "submit_loto_emL.sh"):
        body = (SLURM_DIR / name).read_text()
        assert subprocess.run([_bash(), "-n", str(SLURM_DIR / name)]).returncode == 0
        assert "#SBATCH --account" not in body and "/scratch1" not in body and "/project2" not in body
        assert "$USER" not in body and "id -un" not in body
    text = (SLURM_DIR / "loto_emL.slurm").read_text()
    assert "#SBATCH --array=0-26%4" in text.splitlines() and "PYTHONDONTWRITEBYTECODE=1" in text
    for f in (REPO / "failure_prob" / "engine" / "loto_emL.py", REPO / "docs" / "loto.md"):
        body = f.read_text()
        assert "/scratch1" not in body and "/project2" not in body
    r = subprocess.run([_bash(), str(SLURM_DIR / "loto_emL.slurm")], env=_env(), capture_output=True, text=True,
                       cwd=tmp_path)
    assert r.returncode != 0 and "never run this on a login node" in r.stderr


def test_slurm_stages_end_to_end_with_a_fake_slurm_environment(cache, tmp_path):
    """inner stage with the locked B6 probe for one candidate and seed (twice: reused), select (exit 4: the other
    candidates are missing), the EMLF3 memory guard, and the aggregate stage's need for LOTO_BASE_OUT."""
    base = dict(SLURM_JOB_ID="1", SLURM_ARRAY_JOB_ID="9", SLURM_SUBMIT_DIR=str(REPO), SLURM_CPUS_PER_TASK="1",
                LOTO_PYTHON=sys.executable, LOTO_CACHE_DIR=str(cache), LOTO_OUT=str(tmp_path / "out"),
                LOTO_SEEDS="0", TMPDIR=str(tmp_path), PYTHONPATH=str(REPO))
    job = str(SLURM_DIR / "loto_emL.slurm")
    for _ in range(2):
        r = subprocess.run([_bash(), job], env=_env(**base, SLURM_ARRAY_TASK_ID="1"), capture_output=True, text=True,
                           timeout=900)
        assert r.returncode == 0, r.stdout + r.stderr
        assert "PYTHONDONTWRITEBYTECODE=1" in r.stdout and "inner candidate index 1 done" in r.stdout
    assert r.stdout.count("reusing completed row") == 21
    conf = json.loads((tmp_path / "out" / "inner" / "L02" / "config.json").read_text())
    assert conf["probe"] == "framework_mlp" and not conf["temporary"]
    r = subprocess.run([_bash(), job], env=_env(**base, SLURM_ARRAY_TASK_ID="0", LOTO_EML_STAGE="select"),
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 4 and "MISSING: inner L01: (not run)" in r.stdout and "inner L02" not in r.stdout
    r = subprocess.run([_bash(), job], env=_env(**base, SLURM_ARRAY_TASK_ID="0", LOTO_EML_STAGE="run",
                                                SLURM_MEM_PER_NODE="10240"), capture_output=True, text=True, timeout=120)
    assert r.returncode != 0 and "needs about 16 GB" in r.stdout + r.stderr
    r = subprocess.run([_bash(), job], env=_env(**base, SLURM_ARRAY_TASK_ID="1", LOTO_EML_STAGE="run"),
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 2 and "eml-select" in r.stdout
    r = subprocess.run([_bash(), job], env=_env(**base, SLURM_ARRAY_TASK_ID="0", LOTO_EML_STAGE="aggregate"),
                       capture_output=True, text=True, timeout=120)
    assert r.returncode != 0 and "set LOTO_BASE_OUT" in r.stdout + r.stderr
    r = subprocess.run([_bash(), job], env=_env(**base, SLURM_ARRAY_TASK_ID="0", LOTO_EML_STAGE="aggregate",
                                                LOTO_BASE_OUT=str(tmp_path / "out")), capture_output=True, text=True,
                       timeout=120)
    assert r.returncode != 0 and "not the first-pass LOTO folder" in r.stdout + r.stderr


def test_submit_script_chains_the_stages_with_afterany_and_sizes_them(tmp_path):
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "sbatch").write_text('#!/bin/bash\necho "$*" >> "$SBATCH_LOG"\n'
                                 'n=$(wc -l < "$SBATCH_LOG"); echo "$((7000 + n));cluster"\n')
    (fake / "sbatch").chmod(0o755)
    env = _env(PATH=f"{fake}:{os.environ['PATH']}", SBATCH_LOG=str(tmp_path / "calls"), LOTO_PYTHON="py",
               LOTO_CACHE_DIR="c", LOTO_OUT="o", LOTO_BASE_OUT="b")
    script = str(SLURM_DIR / "submit_loto_emL.sh")
    r = subprocess.run([_bash(), script, "--exclude", "nA,nB"], env=env, capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    inner, select, f3, score, agg = (tmp_path / "calls").read_text().splitlines()
    assert "LOTO_EML_STAGE=inner" in inner and "--array=0-26%4" in inner and "--mem=10G" in inner
    assert "--time=01:30:00" in inner and "--exclude=nA,nB" in inner and "--account" not in inner
    assert "LOTO_EML_STAGE=select" in select and "--dependency=afterany:7001" in select
    assert "LOTO_EML_STAGE=run" in f3 and "--array=0" in f3 and "--mem=24G" in f3 and "afterany:7002" in f3
    assert "LOTO_EML_STAGE=run" in score and "--array=1" in score and "--mem=12G" in score and "afterany:7002" in score
    assert "LOTO_EML_STAGE=aggregate" in agg and "--dependency=afterany:7003:7004" in agg
    assert all(c.endswith("scripts/carc/loto_emL.slurm") for c in (inner, select, f3, score, agg))
    r = subprocess.run([_bash(), script, "--account", "acct", "--max-parallel", "2", "--from", "run", "--dry-run"],
                       env=_env(PATH=env["PATH"]), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    lines = r.stderr.strip().splitlines()
    assert len(lines) == 3 and all("--account=acct" in c for c in lines) and "LOTO_EML_STAGE=inner" not in r.stderr
    assert len((tmp_path / "calls").read_text().splitlines()) == 5             # dry run submitted nothing
    r = subprocess.run([_bash(), script, "--max-parallel", "2", "--dry-run"], env=_env(PATH=env["PATH"]),
                       capture_output=True, text=True)
    assert "--array=0-26%2" in r.stderr
    r = subprocess.run([_bash(), script], env=_env(PATH=env["PATH"]), capture_output=True, text=True)
    assert r.returncode != 0 and "export LOTO_PYTHON first" in r.stderr
    r = subprocess.run([_bash(), script, "--from", "x", "--dry-run"], env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "--from must be" in r.stderr
