"""N3 runner (failure_prob/engine/n3.py, safe_adapter.py, scripts/n3.py, scripts/carc/n3.slurm + submit_n3.sh) on
synthetic caches only: the unseen guard, one unseen read per job, training-set isolation, dry-run == LOTO, the
statistics, locking / attempts, the SAFE adapter (incl. exactness against SAFE's own failure_prob.train), CLI and Slurm.
CPU only. Every number here is synthetic."""
import builtins
import collections
import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from failure_prob.engine import depth_sweep as ds
from failure_prob.engine import loto as L
from failure_prob.engine import loto_emL as E
from failure_prob.engine import n3 as N
from failure_prob.engine import safe_adapter as SA
from synthetic_cache import make_synthetic_cache

AVG_NAMES = ["emb", "block01", "block02", "block03_postnorm", "block03_prenorm"]   # like v1: 0, 1-31, 32, 33
SEEN = [1, 2, 4, 6, 7, 8, 9]
REPO = ds.REPO_ROOT
SLURM_DIR = REPO / "scripts" / "carc"
FAST = {"epochs": 8}
F3_TINY = {"epochs": 3, "early_stopping_patience": 2}
KW = dict(probe_overrides=FAST, f3_overrides={"layers": [1, 2, 4], **F3_TINY},
          safe_overrides={"D1": {"n_epochs": 30}, "D2": {"n_epochs": 30}},
          layer_overrides={"A1": 3, "F-L": 2, "F-M": 1}, safe_layer=3, em_layers=(1, 2), late_layers=(3, 4))
UNSEEN_FILES = {"layers": {1, 2, 3}, "avg": {1, 2, 4}, "F3": {1, 2, 4}, "safe": {3}}
quiet = lambda m: None  # noqa: E731
needs_user = pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0,
                                reason="permission locks do not apply to root")


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    return make_synthetic_cache(tmp_path_factory.mktemp("n3_cache") / "v1", n_layers=5, dim=8, signal_layer=2,
                                layer_names=AVG_NAMES, pools=("mean",), episodes_per_task=10)


def ncfg(cache, test="dry-run", task=4, seeds=(0, 1), bootstrap=200, **kw):
    return N.N3Config(cache_dir=str(cache), test=test, heldout_task=task if test == "dry-run" else None,
                      allow_unseen=test == "unseen", seeds=seeds, bootstrap=bootstrap, **{**KW, **kw})


def run_all(cfg, out, confirm=None, log=quiet, on_group=None, **kw):
    for g in cfg.groups:
        if on_group:
            on_group(g)
        N.run_group(cfg, g, out, confirm=confirm, log=log, **kw)


def signed_text(status="INCLUDED", line=None):
    """A signed-off synthetic pre-registration with the machine-readable EM+L status line (or a custom line)."""
    line = f"  `EM+L status: {status}`" if line is None else line
    return ("# N3 pre-registration (synthetic test copy)\n\n**Status: SIGNED OFF.**\n\n## 4. Finalist selection\n"
            f"- Machine-readable status, set at sign-off and read by the N3 runner (INCLUDED or DROPPED):\n{line}\n")


@pytest.fixture
def signed(tmp_path, monkeypatch):
    """A synthetic signed-off pre-registration and a clean checkout (keeps tests independent of the real file)."""
    p = tmp_path / "prereg_signed.md"
    p.write_text(signed_text("INCLUDED"))
    monkeypatch.setattr(N, "PREREG_PATH", p)
    monkeypatch.setattr(N, "_git_state", lambda: ("a" * 40, False))
    return N.prereg_sha256(p)


# ------------------------------------------------------------------------------------------- module-level runs
@pytest.fixture(scope="module")
def loto_roots(cache, tmp_path_factory):
    """First-pass LOTO (L01-L04 analogues of L12/L31/L32, avg, F3) and the EM+L second pass, seeds 0 and 1."""
    base = tmp_path_factory.mktemp("n3_loto")
    c = L.LotoConfig(str(cache), seeds=(0, 1))
    for det in ("L01", "L02", "L03", "avg"):
        L.run_detector(c, det, base, log=quiet, probe_overrides=FAST)
    L.run_detector(c, "F3", base, log=quiet, f3_overrides={"layers": [1, 2, 4], **F3_TINY})
    eml = tmp_path_factory.mktemp("n3_loto_eml")
    for layer in (1, 2, 3, 4):
        E.run_inner_layer(c, layer, eml, log=quiet, probe_overrides=FAST)
    E.run_selection(eml, (0, 1), (1, 2), (3, 4), log=quiet)
    E.run_combiner(c, L.EMLF3, eml, log=quiet, f3_overrides=F3_TINY)
    E.run_combiner(c, L.EMLSCORE, eml, log=quiet, probe_overrides=FAST)
    return base, eml


@pytest.fixture(scope="module")
def dry_root(cache, loto_roots, tmp_path_factory):
    out = tmp_path_factory.mktemp("n3_dry")
    cfg = ncfg(cache)
    run_all(cfg, out)
    N.aggregate(cfg, out, compare_loto=list(loto_roots), log=quiet)
    return out


@pytest.fixture(scope="module")
def unseen_root(cache, tmp_path_factory):
    """A synthetic UNSEEN-mode run (fake unseen split; flag + confirmation given), counting unseen reads per job."""
    tmp = tmp_path_factory.mktemp("n3_unseen")
    p = tmp / "prereg_signed.md"
    p.write_text(signed_text("INCLUDED"))
    reads = collections.defaultdict(collections.Counter)
    opens = collections.defaultdict(collections.Counter)
    job = {"g": None}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(N, "PREREG_PATH", p)
        mp.setattr(N, "_git_state", lambda: ("b" * 40, False))
        real_read, real_open, real_os_open = ds.read_npy_sequential, builtins.open, os.open

        def counting_read(path, *a, **k):
            if "unseen_test" in str(path):
                reads[job["g"]][Path(path).name] += 1
            return real_read(path, *a, **k)

        def note(path):
            if "unseen_test" in str(path):
                opens[job["g"]][Path(path).name] += 1

        mp.setattr(ds, "read_npy_sequential", counting_read)
        mp.setattr(builtins, "open", lambda f, *a, **k: (note(f), real_open(f, *a, **k))[1])
        mp.setattr(os, "open", lambda f, *a, **k: (note(f), real_os_open(f, *a, **k))[1])
        cfg = ncfg(cache, test="unseen")
        out = tmp / "out"
        run_all(cfg, out, confirm=N.prereg_sha256(p), on_group=lambda g: job.update(g=g))
        job["g"] = "aggregate"
        N.aggregate(cfg, out, log=quiet, confirm=N.prereg_sha256(p).upper())
    return out, reads, opens


# ------------------------------------------------------------------------------------------- unseen guard
def _cli():
    import importlib.util
    spec = importlib.util.spec_from_file_location("n3_cli", REPO / "scripts" / "n3.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.main


def _tracking(monkeypatch, cache):
    """Record every path handed to np.load / open / os.open / Path.read_bytes|read_text; raise on unseen_test."""
    seen = []
    real_load, real_open, real_os_open = np.load, builtins.open, os.open
    real_rb, real_rt = Path.read_bytes, Path.read_text

    def note(p):
        s = str(p)
        seen.append(s)
        if "unseen_test" in s:
            raise AssertionError(f"opened {s}")

    monkeypatch.setattr(np, "load", lambda p, *a, **k: (note(p), real_load(p, *a, **k))[1])
    monkeypatch.setattr(builtins, "open", lambda p, *a, **k: (note(p), real_open(p, *a, **k))[1])
    monkeypatch.setattr(os, "open", lambda p, *a, **k: (note(p), real_os_open(p, *a, **k))[1])
    monkeypatch.setattr(Path, "read_bytes", lambda self: (note(self), real_rb(self))[1])
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: (note(self), real_rt(self, *a, **k))[1])
    return seen


def test_unseen_mode_refuses_without_the_flag_or_the_confirmation_before_opening_any_file(cache, tmp_path,
                                                                                        monkeypatch, signed):
    out = tmp_path / "out"
    seen = _tracking(monkeypatch, cache)
    with pytest.raises(N.GuardError, match="--allow-unseen"):
        N.check_unseen_unlock(False, signed)
    assert seen == []                                                  # nothing at all was opened
    no_flag = N.N3Config(cache_dir=str(cache), test="unseen", **KW)
    with pytest.raises(N.GuardError, match="--allow-unseen"):
        N.run_group(no_flag, "layers", out, confirm=signed, log=quiet)
    assert seen == []
    cfg = ncfg(cache, test="unseen")
    flipped = ("0" if signed[0] != "0" else "1") + signed[1:20]
    for bad in (None, "", "0" * 16, signed[:8], signed[:16], signed[:63], signed + "0", signed[:62] + "zz",
                flipped):
        with pytest.raises(N.GuardError):
            N.run_group(cfg, "layers", out, confirm=bad, log=quiet)
    assert not [s for s in seen if str(cache) in s or str(out) in s]  # only the pre-registration was read
    assert not out.exists()
    # the CLI refuses the same way, before it imports the engine or opens a file
    cli = _cli()
    for argv, env in ((["run", "--test", "unseen", "--group", "layers", "--cache", str(cache), "--out", str(out)], {}),
                      (["run", "--test", "unseen", "--allow-unseen", "--group", "layers", "--cache", str(cache),
                        "--out", str(out)], {"N3_CONFIRM": "deadbeefdeadbeef"}),
                      (["aggregate", "--test", "unseen", "--out", str(out)], {})):
        monkeypatch.delenv("N3_CONFIRM", raising=False)
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        assert cli(argv) == 5
    assert not [s for s in seen if str(cache) in s or str(out) in s] and not out.exists()


def test_a_draft_pre_registration_refuses_unseen_even_when_confirmed(cache, tmp_path, monkeypatch):
    p = tmp_path / "prereg_draft.md"
    p.write_text(signed_text("INCLUDED").replace("**Status: SIGNED OFF.**", "**Status: DRAFT.** Not signed off."))
    monkeypatch.setattr(N, "PREREG_PATH", p)
    sha = N.prereg_sha256(p)
    with pytest.raises(N.GuardError, match="DRAFT"):
        N.check_unseen_unlock(True, sha)
    with pytest.raises(N.GuardError, match="DRAFT"):
        N.run_group(ncfg(cache, test="unseen"), "layers", tmp_path / "out", confirm=sha, log=quiet)
    assert not (tmp_path / "out").exists()


def test_the_real_pre_registration_is_signed_and_passes_the_guard_with_its_full_sha256():
    # signed off 2026-11-30; N3_CONFIRM = this file's sha256, recorded at sign-off
    sha = N.prereg_sha256()
    assert N.PREREG_PATH.name == "n3_preregistration.md" and N.PREREG_PATH.exists()
    assert N.check_unseen_unlock(True, sha, eml=True) == sha
    with pytest.raises(N.GuardError, match="--no-eml"):
        N.check_unseen_unlock(True, sha, eml=False)
    with pytest.raises(N.GuardError, match="does not match"):
        N.check_unseen_unlock(True, sha[:-1] + ("0" if sha[-1] != "0" else "1"), eml=True)


def test_confirmation_must_be_the_full_sha256_in_any_case(tmp_path):
    p = tmp_path / "pre.md"
    p.write_text(signed_text("INCLUDED"))
    sha = N.prereg_sha256(p)
    assert N.check_unseen_unlock(True, sha, p) == sha
    assert N.check_unseen_unlock(True, sha.upper(), p) == sha
    assert N.check_unseen_unlock(True, f"  {sha}\n", p) == sha
    for bad in (sha[:12], sha[:16], sha[:63], sha + "a", "0" * 64):
        with pytest.raises(N.GuardError, match="full 64-hex-digit"):
            N.check_unseen_unlock(True, bad, p)
    p.write_text(signed_text("INCLUDED") + "\nedited after sign-off\n")      # the sha follows the file on disk
    with pytest.raises(N.GuardError, match="does not match"):
        N.check_unseen_unlock(True, sha, p)


@pytest.mark.parametrize("status,eml,ok", [("INCLUDED", True, True), ("INCLUDED", False, False),
                                           ("DROPPED", False, True), ("DROPPED", True, False)])
def test_eml_status_line_decides_no_eml_in_the_unseen_run(tmp_path, monkeypatch, cache, status, eml, ok):
    p = tmp_path / "pre.md"
    p.write_text(signed_text(status))
    sha = N.prereg_sha256(p)
    assert N.prereg_eml_status(p) == status
    if ok:
        assert N.check_unseen_unlock(True, sha, p, eml=eml) == sha
    else:
        with pytest.raises(N.GuardError, match=status):
            N.check_unseen_unlock(True, sha, p, eml=eml)
    # the engine entry points and the CLI enforce it too, before any cache or output file is touched
    monkeypatch.setattr(N, "PREREG_PATH", p)
    monkeypatch.setattr(N, "_git_state", lambda: ("a" * 40, False))
    out = tmp_path / "out"
    cfg = N.N3Config(cache_dir=str(cache), test="unseen", allow_unseen=True, eml=eml, **KW)
    if not ok:
        with pytest.raises(N.GuardError, match=status):
            N.run_group(cfg, "layers", out, confirm=sha, log=quiet)
        with pytest.raises(N.GuardError, match=status):
            N.aggregate(cfg, out, confirm=sha, log=quiet)
        monkeypatch.setenv("N3_CONFIRM", sha)
        argv = ["run", "--test", "unseen", "--allow-unseen", "--group", "layers", "--cache", str(cache), "--out",
                str(out)] + ([] if eml else ["--no-eml"])
        assert _cli()(argv) == 5
        assert not out.exists()
    else:
        assert L.EMLF3 in cfg.detectors if eml else (L.EMLF3 not in cfg.detectors and "eml" not in cfg.groups)


@pytest.mark.parametrize("line", ["", "  `EM+L status: MAYBE`", "  `EM+L status: included`", "  EM+L status:",
                                  "  `EM+L status: INCLUDED`\n  `EM+L status: DROPPED`"])
def test_a_missing_or_invalid_eml_status_line_refuses_the_unseen_run(tmp_path, line):
    p = tmp_path / "pre.md"
    p.write_text(signed_text(line=line))
    sha = N.prereg_sha256(p)
    for eml in (True, False):
        with pytest.raises(N.GuardError, match="EM\\+L status"):
            N.check_unseen_unlock(True, sha, p, eml=eml)


def test_the_real_pre_registration_has_a_valid_eml_status_line():
    assert N.prereg_eml_status() in ("INCLUDED", "DROPPED")


def test_dry_run_keeps_no_eml_optional(cache):
    for eml in (True, False):
        cfg = N.N3Config(cache_dir=str(cache), test="dry-run", heldout_task=4, eml=eml, **KW)
        assert ("eml" in cfg.groups) == eml


@pytest.mark.parametrize("mode", ["dry-run", "unseen"])
def test_d3_safe_lstm_is_dropped_and_refused_in_every_run_mode(cache, tmp_path, monkeypatch, signed, mode):
    """D3 (SAFE LSTM) was dropped from the pre-registration: no N3 detector set or group contains it, and asking for
    it is refused before any cache or output file is opened."""
    cfg = ncfg(cache, test=mode)
    assert "D3" not in cfg.detectors and "safe_lstm" not in cfg.groups and "safe_lstm" not in N.GROUPS
    assert N.SAFE_DETECTORS == ("D1", "D2", "D4") and not [s for s in N._secondary(cfg) if "D3" in s]
    out = tmp_path / "out"
    seen = _tracking(monkeypatch, cache)
    with pytest.raises(N.GuardError, match="dropped"):
        N.run_group(cfg, "safe_lstm", out, confirm=signed, log=quiet)
    with pytest.raises(N.GuardError, match="dropped"):
        N.run_safe(out, cfg, None, {}, quiet, ["D1", "D3"])
    argv = ["run", "--test", mode, "--group", "safe_lstm", "--cache", str(cache), "--out", str(out)]
    argv += ["--heldout-task", "4"] if mode == "dry-run" else ["--allow-unseen"]
    monkeypatch.setenv("N3_CONFIRM", signed)
    assert _cli()(argv) == 5
    assert not [x for x in seen if str(cache) in x or str(out) in x] and not out.exists()
    monkeypatch.undo()
    r = _slurm(tmp_path, cache, N3_TEST="dry-run", N3_HELDOUT_TASK="4", N3_GROUP="safe_lstm")
    assert r.returncode != 0 and "dropped" in r.stdout + r.stderr and not out.exists()


def test_config_refuses_mixed_modes():
    with pytest.raises(ValueError, match="heldout-task"):
        N.N3Config(cache_dir="c", test="dry-run")
    with pytest.raises(ValueError, match="unseen task"):
        N.N3Config(cache_dir="c", test="dry-run", heldout_task=3)
    with pytest.raises(ValueError, match="--allow-unseen belongs"):
        N.N3Config(cache_dir="c", test="dry-run", heldout_task=4, allow_unseen=True)
    with pytest.raises(ValueError, match="dry-run only"):
        N.N3Config(cache_dir="c", test="unseen", heldout_task=4)
    with pytest.raises(N.GuardError):
        N.UnseenFeatures("c")                                       # never without a passed unlock


@needs_user
def test_dry_run_never_touches_unseen_test(cache, tmp_path, monkeypatch):
    copy = tmp_path / "v1"
    shutil.copytree(cache, copy)
    locked = sorted((copy / "features").glob("*/unseen_test"))
    assert locked
    for d in locked:
        d.chmod(0)
    try:
        seen = _tracking(monkeypatch, copy)
        cfg = ncfg(copy, seeds=(0,), bootstrap=20)
        run_all(cfg, tmp_path / "out")
        N.aggregate(cfg, tmp_path / "out", log=quiet)
        monkeypatch.undo()
    finally:
        for d in locked:
            d.chmod(stat.S_IRWXU)
    assert not [s for s in seen if "unseen_test" in s or "norm_stats" in s]
    assert (tmp_path / "out" / N.COMPLETE).exists()


# ------------------------------------------------------------------------------------------- one unseen read per job
def test_unseen_run_reads_each_needed_unseen_file_exactly_once_per_job(unseen_root):
    out, reads, opens = unseen_root
    sel = json.loads((out / "eml" / "selection.json").read_text())
    want = {**UNSEEN_FILES, "eml": {sel["em_layer"], sel["late_layer"]}}
    for group, layers in want.items():
        names = {f"L{l:02d}.npy" for l in layers}
        assert dict(reads[group]) == {n: 1 for n in names}, group     # one loader read per file and job
        assert dict(opens[group]) == {n: 2 for n in names}, group     # = its header open + one chunk read
    assert "aggregate" not in reads and "aggregate" not in opens    # statistics read score files only
    assert (out / N.COMPLETE).exists()
    prov = json.loads((out / N.RUN_CONFIG).read_text())["provenance"]
    assert prov["allow_unseen"] is True and prov["test"] == "unseen" and prov["git_commit"] == "b" * 40


def test_unseen_run_trains_on_all_seen_episodes_and_tests_on_the_unseen_tasks(cache, unseen_root):
    out, _, _ = unseen_root
    eps = pd.read_csv(cache / "episodes.csv")
    unseen_ids = eps[eps.split == "unseen_test"].trajectory_id.tolist()
    n_seen = int((eps.split != "unseen_test").sum())
    for det in ncfg(cache, test="unseen").detectors:
        for seed in (0, 1):
            row = json.loads(N.seed_row_path(out, det, seed).read_text())
            assert row["n_train_rollouts"] == n_seen == 70, det       # 7 tasks x 10 (real cache: 350)
            assert row["test_tasks"] == [0, 3, 5] and row["n_test_rollouts"] == len(unseen_ids)
            d = ds.load_eval_input(N.scores_file(out, det, seed))
            assert d.trajectory_ids == unseen_ids
            assert [len(s) for s in d.step_scores] == eps.set_index("trajectory_id").loc[unseen_ids].length.tolist()
            for h in row["holdout_trajectory_ids"]:
                assert h not in unseen_ids
    t = pd.read_csv(out / "stats" / "per_task.csv")
    assert len(t) == 10 * 3 and t.roc_auc_ci95_low.notna().all() and t.roc_auc_ci95_high.notna().all()
    assert set(t.task_id) == {0, 3, 5}


def _perturbed(cache, dst, split, task=None):
    shutil.copytree(cache, dst)
    eps = pd.read_csv(cache / "episodes.csv")
    rng = np.random.default_rng(3)
    for f in sorted((dst / "features" / "mean" / split).glob("L*.npy")):
        a = np.load(f, mmap_mode="r+")
        for ep in eps[(eps.split == split) & ((eps.task_id == task) if task is not None else True)].itertuples():
            a[ep.row_start:ep.row_end] += (2 + rng.standard_normal((ep.length, a.shape[1]))).astype(np.float16)
        a.flush()
        del a
    return dst


@pytest.mark.parametrize("mode", ["unseen", "dry-run"])
def test_perturbing_the_test_episodes_changes_no_statistic_holdout_or_model(cache, tmp_path, signed, mode):
    """Training uses exactly the training episodes: statistics, holdouts, records and trained models are unchanged
    when every test episode's features change (unseen: the unseen split; dry-run: the held-out seen task)."""
    if mode == "unseen":
        pert = _perturbed(cache, tmp_path / "v1", "unseen_test")
    else:
        pert = _perturbed(cache, tmp_path / "v1", "train", task=4)
        pert = _perturbed(pert, tmp_path / "v1b", "seen_val", task=4)
    datas = []
    for c in (cache, pert):
        cfg = ncfg(c, test=mode)
        un = N.UnseenFeatures(c, unlocked=True) if mode == "unseen" else None
        datas.append(N.N3Data(cfg, log=quiet, unseen=un))
    a, b = datas
    assert len(a.train_episodes) == (70 if mode == "unseen" else 60)
    tr_a, te_a, st_a = a.layer_records([2])
    tr_b, te_b, st_b = b.layer_records([2])
    assert L.stats_digest(st_a) == L.stats_digest(st_b)
    assert all(torch.equal(x["features"], y["features"]) for x, y in zip(tr_a, tr_b))
    assert not all(torch.equal(x["features"], y["features"]) for x, y in zip(te_a, te_b))   # perturbation applied
    for seed in (0, 1):
        assert L.holdout_ids(tr_a, seed) == L.holdout_ids(tr_b, seed)
        fa, fb = L.fit_b6(tr_a, seed, L.make_probe(FAST)), L.fit_b6(tr_b, seed, L.make_probe(FAST))
        assert all(np.array_equal(x, y) for x, y in zip(fa.step_scores(tr_a), fb.step_scores(tr_b)))
    av_a, avt_a, da = a.avg_records([1, 4])
    av_b, avt_b, db = b.avg_records([1, 4])
    assert da == db and all(torch.equal(x["features"], y["features"]) for x, y in zip(av_a, av_b))
    # SAFE: the same training rollouts (raw and z-scored with the training statistics)
    for d in (a, b):
        d._arr = d.seen.read_layer(3)
        d._stats = L.fold_stats(L.task_sums(d.seen.episodes, d._arr), d.train_tasks)
    assert all(np.array_equal(x, y) for x, y in zip(a._stats[:2], b._stats[:2]))
    raws = [d.unseen.raw(3) if mode == "unseen" else None for d in (a, b)]
    ra = N.safe_inputs(a, a.cfg, a._arr, raws[0], a._stats)
    rb = N.safe_inputs(b, b.cfg, b._arr, raws[1], b._stats)
    assert all(torch.equal(x.hidden_states, y.hidden_states) for x, y in zip(ra[0], rb[0]))
    fa = SA.fit("D2", ra[0], 0, overrides={"n_epochs": 5}, log=quiet)
    fb = SA.fit("D2", rb[0], 0, overrides={"n_epochs": 5}, log=quiet)
    assert all(torch.equal(fa.model.state_dict()[k], fb.model.state_dict()[k]) for k in fa.model.state_dict())


# ------------------------------------------------------------------------------------------- dry-run == LOTO
def test_dry_run_equals_the_loto_fold_rows_for_b6_avg_f3_and_eml(dry_root, loto_roots):
    c = pd.read_csv(dry_root / "stats" / "compare_loto.csv")
    assert set(c.detector) == {"A1", "F-L", "F-M", "F-A", "F-3", "EMLF3", "EMLscore"}
    assert len(c) == 7 * 2 and c.available.all()
    assert (c.verdict == "identical").all(), c[["detector", "seed", "verdict", "max_abs_step_diff"]]
    assert (c.max_abs_step_diff == 0).all() and c.same_trajectory_ids.all()
    single = c[c.detector.isin(["A1", "F-L", "F-M", "F-3"])]
    assert single.stats_digest_match.all() and c[c.detector != "EMLscore"].holdout_match.all()
    # the EM+L layers chosen by the N3 inner LOTO are loto_emL's for outer fold 4
    sel = json.loads((dry_root / "eml" / "selection.json").read_text())
    loto_sel = next(f for f in E.load_selection(loto_roots[1])["folds"] if f["held_out"] == 4)
    assert (sel["em_layer"], sel["late_layer"]) == (loto_sel["em_layer"], loto_sel["late_layer"])
    for name, v in sel["inner_roc_auc"].items():
        assert v == pytest.approx(loto_sel["inner_roc_auc"][name], abs=1e-12)


def test_dry_run_outputs_scores_and_provenance(cache, dry_root):
    cfg = ncfg(cache)
    eps = pd.read_csv(cache / "episodes.csv").set_index("trajectory_id")
    want = {k: N.provenance(cfg, None)[k] for k in ("config_digest", "prereg_sha256", "seeds", "detectors")}
    assert want["prereg_sha256"] == N.prereg_sha256()
    for det in cfg.detectors:
        for seed in cfg.seeds:
            row = json.loads(N.seed_row_path(dry_root, det, seed).read_text())
            p = row["provenance"]
            assert {k: p[k] for k in want} == want and p["allow_unseen"] is False and p["cache_manifest_sha256"]
            assert not ({"slurm_job_id", "slurm_array_job_id", "log_path", "hostname", "host"} & (set(row) | set(p)))
            with np.load(N.scores_file(dry_root, det, seed)) as z:
                assert json.loads(str(z["provenance"]))["config_digest"] == want["config_digest"]
                flat, off, ids = z["step_scores"], z["offsets"], [str(t) for t in z["trajectory_ids"]]
                ep_s, hz = z["episode_scores"], z["horizons"]
            assert row["n_train_rollouts"] == 60 and set(eps.loc[ids].task_id) == {4}
            for i, t in enumerate(ids):                         # full-length per-step scores; B4 episode score
                assert off[i + 1] - off[i] == eps.at[t, "length"]
                assert hz[i] == min(eps.at[t, "length"], eps.at[t, "task_min_step"])
                assert float(flat[off[i]:off[i] + hz[i]].max()) == ep_s[i]
    e = pd.read_csv(dry_root / "stats" / "episode_scores.csv")
    assert len(e) == 10 * 2 * 10 and set(e.detector) == set(cfg.detectors)
    assert (e.config_digest == want["config_digest"]).all() and not e.allow_unseen.any()
    s = pd.read_csv(dry_root / "stats" / "summary.csv")
    assert list(s.detector) == list(cfg.detectors) and s.temporary.all()
    done = json.loads((dry_root / N.COMPLETE).read_text())
    assert "stats/primary.csv" in done["files"] and "detectors/D4/seed1.scores.npz" in done["files"]
    assert not any("D3" in f for f in done["files"]) and not N.det_dir(dry_root, "D3").exists()
    for rel, sha in done["files"].items():
        assert N._sha_file(dry_root / rel) == sha
    assert not (dry_root / N.RUNNING).exists()


# ------------------------------------------------------------------------------------------- statistics
def test_holm_on_a_hand_checked_example():
    # sorted p: .005 x4 = .02, .01 x3 = .03, .03 x2 = .06, .04 x1 = .04 -> running max .06
    adj, rej = N.holm([0.01, 0.04, 0.03, 0.005], 0.05)
    assert adj == pytest.approx([0.03, 0.06, 0.06, 0.02]) and rej == [True, False, False, True]
    adj, rej = N.holm([0.2, float("nan")], 0.05)
    assert adj == [0.4, 1.0] and rej == [False, False]
    adj, _ = N.holm([0.5, 0.6, 0.7])
    assert adj == [1.0, 1.0, 1.0]


def _oof(det, scores, labels, tasks, seeds=(0, 1, 2)):
    return L.OOF(det, None, det, False, [f"e{i}" for i in range(len(labels))], np.asarray(labels), np.asarray(tasks),
                 {s: np.asarray(scores, float) + 0.0 for s in seeds})


def test_paired_bootstrap_identity_task_mean_and_the_co_primary_97_5_interval():
    rng = np.random.default_rng(0)
    y = np.array([1, 0] * 15)
    t = np.repeat([0, 3, 5], 10)
    a = _oof("A1", rng.random(30) + 0.3 * y, y, t)
    same = _oof("F-L", a.scores[0], y, t)
    other = _oof("F-M", rng.random(30) + 0.6 * y, y, t)
    ev = L.evaluate_oofs([a, same, other], reference="A1", n_boot=400, seed=1, strata=N.STRATA)
    for metric in ("roc_auc", "roc_auc_taskmean"):
        p = N.paired(ev, "F-L", "A1", metric, N.PRIMARY_CI)
        assert p["delta"] == 0 and (p["ci_low"], p["ci_high"]) == (0.0, 0.0) and p["p_two_sided"] == 1.0
    p = N.paired(ev, "F-M", "A1", "roc_auc_taskmean", 0.975)
    d = np.asarray(ev["boots"]["F-M"]["roc_auc_taskmean"]) - np.asarray(ev["boots"]["A1"]["roc_auc_taskmean"])
    assert (p["ci_low"], p["ci_high"]) == pytest.approx((np.percentile(d, 1.25), np.percentile(d, 98.75)))
    p95 = N.paired(ev, "F-M", "A1", "roc_auc_taskmean", 0.95)
    assert p["ci_low"] <= p95["ci_low"] and p["ci_high"] >= p95["ci_high"]       # 97.5% is wider
    # task-mean = mean of the per-task ROC-AUCs (hand-checked against rank AUCs per task)
    m = L.oof_metrics(y, other.scores[0], t)
    want = np.mean([L.rank_auc(y[t == k], other.scores[0][t == k]) for k in (0, 3, 5)])
    assert m["roc_auc_taskmean"] == pytest.approx(want) and p["detector_value"] == pytest.approx(want)
    # every resample keeps each task's outcome counts (task x outcome strata)
    strata = L.make_strata(y, t, N.STRATA)
    for idx in L.stratified_resamples(strata, 10, seed=1):
        assert sorted(strata[idx]) == sorted(strata)


def test_primary_and_secondary_tables(dry_root, cache):
    cfg = ncfg(cache)
    p = pd.read_csv(dry_root / "stats" / "primary.csv")
    assert list(p.test_id) == ["test 1", "test 2"]
    assert list(zip(p.detector, p.reference, p.metric)) == [("F-L", "A1", "roc_auc"), ("F-M", "A1",
                                                                                       "roc_auc_taskmean")]
    assert (p.ci_level == 0.975).all() and (p.alpha == 0.025).all()
    assert ((p.p_two_sided < 0.025) == p.significant).all()
    s = pd.read_csv(dry_root / "stats" / "secondary.csv")
    assert list(zip(s.detector, s.reference, s.metric)) == [tuple(x) for x in N.SECONDARY]
    assert (s.holm_family_size == 9).all() and (s.ci_level == 0.95).all()
    adj, rej = N.holm(s.p_two_sided.tolist())
    assert s.p_holm.tolist() == pytest.approx(adj) and s.reject_holm.tolist() == rej
    summ = pd.read_csv(dry_root / "stats" / "summary.csv").set_index("detector")
    for _, r in s.iterrows():
        col = f"{r.metric}_mean"
        assert r.delta == pytest.approx(summ.loc[r.detector, col] - summ.loc[r.reference, col])
    t = pd.read_csv(dry_root / "stats" / "per_task.csv")
    assert set(t.detector) == set(cfg.detectors) and len(t) == 10       # one test task in the dry-run
    assert t.roc_auc_ci95_low.notna().all()
    no_eml = N.N3Config(cache_dir="c", test="dry-run", heldout_task=4, eml=False)
    assert len(N._secondary(no_eml)) == 6 and L.EMLF3 not in no_eml.detectors
    assert L.EMLF3 in N.N3Config(cache_dir="c", test="unseen", allow_unseen=True).detectors   # F-EM on by default


# ------------------------------------------------------------------------------------------- locking
def test_complete_only_after_every_output_and_nothing_starts_after_it(cache, tmp_path):
    cfg = ncfg(cache, seeds=(0,), bootstrap=20)
    out = tmp_path / "out"
    for g in cfg.groups[:-1]:
        N.run_group(cfg, g, out, log=quiet)
    with pytest.raises(N.Incomplete) as e:
        N.aggregate(cfg, out, log=quiet)
    assert cfg.groups[-1] in e.value.missing and not (out / N.COMPLETE).exists()
    assert not (out / "stats").exists()
    N.run_group(cfg, cfg.groups[-1], out, log=quiet)
    N.aggregate(cfg, out, log=quiet)
    assert (out / N.COMPLETE).exists() and not (out / N.RUNNING).exists()
    with pytest.raises(N.GuardError, match="COMPLETE"):
        N.run_group(cfg, "layers", out, log=quiet)
    with pytest.raises(N.GuardError, match="COMPLETE"):
        N.aggregate(cfg, out, log=quiet)


def test_crash_then_unchanged_resubmit_is_allowed_and_a_changed_one_refused(cache, tmp_path, monkeypatch, signed):
    cfg = ncfg(cache, test="unseen", seeds=(0,), bootstrap=20)
    out = tmp_path / "out"
    real = N.RUNNERS["layers"]

    def crash(out_, cfg_, data, prov, log, dets):
        real(out_, cfg_, data, prov, log, dets[:1])                      # A1 finishes, then the job dies
        raise RuntimeError("simulated node failure")

    monkeypatch.setitem(N.RUNNERS, "layers", crash)
    with pytest.raises(RuntimeError, match="simulated"):
        N.run_group(cfg, "layers", out, confirm=signed, submission="s1", log=quiet)
    assert (out / N.RUNNING).exists() and not (out / N.COMPLETE).exists()
    assert not N.group_done_path(out, "layers").exists() and N.row_done(out, "A1", 0, N.config_digest(cfg))
    monkeypatch.setitem(N.RUNNERS, "layers", real)
    with pytest.raises(N.GuardError, match="reason"):                    # a new submission must say why
        N.run_group(cfg, "layers", out, confirm=signed, submission="s2", log=quiet)
    msgs = []
    N.run_group(cfg, "layers", out, confirm=signed, submission="s2", reason="node failure", log=msgs.append)
    assert any("A1: every seed already complete" in m for m in msgs)    # finished work is reused, not redone
    attempts = N._read_attempts(out)
    assert [a["reason"] for a in attempts] == ["first attempt", "node failure"]
    assert {a["git_commit"] for a in attempts} == {"a" * 40} and len({a["config_digest"] for a in attempts}) == 1
    assert all(set(a) >= {"time_utc", "git_commit", "config_digest", "reason", "prereg_sha256"} for a in attempts)
    assert not any("host" in k or "job" in k for a in attempts for k in a)
    monkeypatch.setattr(N, "_git_state", lambda: ("c" * 40, False))     # another commit
    with pytest.raises(N.GuardError, match="unchanged resubmit"):
        N.run_group(cfg, "avg", out, confirm=signed, submission="s3", reason="x", log=quiet)
    monkeypatch.setattr(N, "_git_state", lambda: ("a" * 40, False))
    other = ncfg(cache, test="unseen", seeds=(0, 1), bootstrap=20)       # another configuration
    with pytest.raises(N.GuardError, match="unchanged resubmit"):
        N.run_group(other, "avg", out, confirm=signed, submission="s3", reason="x", log=quiet)
    monkeypatch.setattr(N, "_git_state", lambda: ("a" * 40, True))      # uncommitted changes
    with pytest.raises(N.GuardError, match="clean"):
        N.run_group(cfg, "avg", out, confirm=signed, submission="s2", log=quiet)
    assert len(N._read_attempts(out)) == 2


# ------------------------------------------------------------------------------------------- SAFE adapter
def test_safe_baselines_train_and_score_on_the_same_in_memory_test_features(cache, tmp_path, signed, monkeypatch):
    cfg = ncfg(cache, test="unseen", seeds=(0,), bootstrap=20)
    raws, seen_tests = [], {}
    real_raw, real_fit = N.UnseenFeatures.raw, SA.fit

    def raw(self, layer):
        out = real_raw(self, layer)
        raws.append((layer, out))
        return out

    def fit(det, train, seed, **kw):
        f = real_fit(det, train, seed, **kw)
        real_scores = f.step_scores

        def step_scores(rollouts):
            seen_tests[det] = [r.hidden_states.numpy().copy() for r in rollouts]
            return real_scores(rollouts)

        f.step_scores = step_scores
        return f

    monkeypatch.setattr(N.UnseenFeatures, "raw", raw)
    monkeypatch.setattr(SA, "fit", fit)
    out = tmp_path / "out"
    N.run_group(cfg, "safe", out, confirm=signed, log=quiet)
    assert [l for l, _ in raws] == [3]                                   # one unseen read for the job, L32 analogue
    (_, r1), = raws
    assert set(seen_tests) == {"D1", "D2", "D4"}
    stats = json.loads(N.seed_row_path(out, "D2", 0).read_text())["train_stats_digest"]
    data = L.LotoData(cache, log=quiet)
    arr = data.read_layer(3)
    mean, std, n = L.fold_stats(L.task_sums(data.episodes, arr), SEEN)
    assert L.stats_digest([(mean, std, n)]) == stats                    # D2: z-scored with the 70 training episodes
    for det in ("D1", "D4"):
        assert all(np.array_equal(a, b) for a, b in zip(seen_tests[det], r1))
    assert all(np.allclose(a, L.zscore(b, mean, std)) for a, b in zip(seen_tests["D2"], r1))
    for det in N.SAFE_DETECTORS:
        row = json.loads(N.seed_row_path(out, det, 0).read_text())
        assert row["n_train_rollouts"] == 70 and row["n_test_rollouts"] == 30
        assert json.loads(row["fit"])["selection"] == "final epoch (no checkpoint selection)"


def test_safe_winner_settings_match_the_manifests_and_hydra_composition():
    from hydra import compose, initialize_config_module
    from omegaconf import OmegaConf
    want = {"D1": ("indep", ["model.lr=3e-4", "model.lambda_reg=1.0", "model.batch_size=64", "model.n_epochs=1000"]),
            "D2": ("indep", ["model.lr=1e-4", "model.lambda_reg=1e-2", "model.batch_size=64", "model.n_epochs=1000"]),
            "D3": ("lstm", ["model.lr=3e-4", "model.lambda_reg=1.0", "model.batch_size=64", "model.n_epochs=1000"]),
            "D4": ("embed", ["model.n_epochs=1", "model.distance=cosine", "model.use_success_only=False",
                             "model.topk=10", "model.cumsum=True"])}
    with initialize_config_module(version_base=None, config_module="failure_prob.conf"):
        for det, (model, over) in want.items():
            composed = compose(config_name="config", overrides=["dataset=openvla_cache", "dataset.cache_root=x",
                                                                f"model={model}", *over])
            mine = SA.make_cfg(det, 0)
            assert OmegaConf.to_container(mine.model) == OmegaConf.to_container(composed.model), det
            assert mine.train.roc_every == composed.train.roc_every == 25
            assert not mine.dataset.normalize_hidden_states and not mine.dataset.load_to_cuda
    assert SA.SAFE_SPECS["D2"]["normalize"] and not any(SA.SAFE_SPECS[d]["normalize"] for d in ("D1", "D3", "D4"))


_STUB_TRAIN = """
import sys, types
class _S:
    def __init__(self, *a, **k): pass
    def __call__(self, *a, **k): return _S()
    def __getattr__(self, n):
        if n.startswith("__"): raise AttributeError(n)
        return _S()
class _W(types.ModuleType):
    def __getattr__(self, n):
        if n.startswith("__"): raise AttributeError(n)
        return _S()
w = _W("wandb"); w.__file__ = "wandb_stub"
sys.modules["wandb"] = w            # SAFE's train.py, unchanged, with wandb replaced by a no-op stub
import torch; torch.set_num_threads(1)
from failure_prob.train import main
main()
"""


@pytest.fixture(scope="module")
def safe_cache(tmp_path_factory):
    """A tiny cache in the real layout (build_cache.py, 34 layers incl. L32, splits.json), as test_openvla_cache."""
    from test_shared_cache import KIT, run, write_rollouts
    tmp = tmp_path_factory.mktemp("n3_safe")
    raw = tmp / "rollouts" / "libero_10"
    write_rollouts(raw)
    r = run(KIT / "build_cache.py", "--rollout-dir", raw, "--cache-root", tmp / "cache", "--expect-episodes", 4)
    assert r.returncode == 0, r.stderr + r.stdout
    return tmp / "cache" / "v1"


@pytest.mark.parametrize("det,model,epochs", [("D1", "indep", 30), ("D3", "lstm", 30), ("D4", "embed", 1)])
def test_adapter_reproduces_safes_own_training_loop_exactly(safe_cache, tmp_path, det, model, epochs):
    """failure_prob.train.main (unchanged; wandb stubbed) vs the adapter, same seed and settings: identical weights
    and identical seen_val scores. 30 epochs cover the eval epochs 0 and 25 and the last one (roc_every 25), so the
    replayed eval RNG draws matter (the LSTM's weights differ without them)."""
    over = {"n_epochs": epochs} if model == "embed" else {"n_epochs": epochs, "batch_size": 8}
    args = [f"model.{k}={v}" for k, v in {**SA.SAFE_SPECS[det]["model_args"], **over}.items()]
    env = {**os.environ, "PYTHONPATH": str(REPO), "MPLBACKEND": "Agg", "CUDA_VISIBLE_DEVICES": "",
           "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1"}
    cmd = [sys.executable, "-c", _STUB_TRAIN, "dataset=openvla_cache", f"dataset.cache_root={safe_cache}",
           "dataset.expected_split_sizes=null", f"model={model}", *args, "train.seed=1", "train.eval_save_ckpt=True",
           f"train.wandb_dir={tmp_path}", f"train.logs_save_root={tmp_path / 'logs'}", f"hydra.run.dir={tmp_path / 'h'}"]
    r = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    from omegaconf import OmegaConf
    from failure_prob.data import openvla_cache
    c = OmegaConf.create({"dataset": {"cache_root": str(safe_cache), "layer": 32, "token_idx_rel": "mean",
                                      "expected_split_sizes": None}})
    rs = openvla_cache.split_rollouts(c, openvla_cache.load_rollouts(c))
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        fitted = SA.fit(det, rs["train"], 1, overrides=over, log=quiet)
        mine = fitted.step_scores(rs["val_seen"])
        if model != "embed":
            (ckpt,) = (tmp_path / "logs").glob("**/model_final.ckpt")
            state = torch.load(ckpt, map_location="cpu")
            assert all(torch.equal(fitted.model.state_dict()[k], state[k]) for k in state)
            ref = SA.FittedSafe(det, fitted.cfg, type(fitted.model)(fitted.cfg, fitted.model.input_dim))
            ref.model.load_state_dict(state)
            theirs = ref.step_scores(rs["val_seen"])
            assert all(np.array_equal(a, b) for a, b in zip(mine, theirs))
        if model == "lstm":
            no_replay = SA.fit(det, rs["train"], 1, eval_splits=0, overrides=over, log=quiet)
            assert not all(torch.equal(no_replay.model.state_dict()[k], state[k]) for k in state)
    finally:
        torch.set_num_threads(threads)
    # dump_safe_scores.py (the script behind C1-C3's committed scores) gives the same seen_val scores
    if True:
        (run_dir,) = {p.parent for p in (tmp_path / "logs").glob("**/config.yaml")}
        r = subprocess.run([sys.executable, "-c", "import sys,types; sys.modules['wandb']=types.ModuleType('wandb');"
                            "sys.argv=sys.argv[1:]; import runpy; runpy.run_path(sys.argv[0], run_name='__main__')",
                            str(REPO / "scripts" / "dump_safe_scores.py"), "--run-dir", str(run_dir), "--seed", "1",
                            "--out-dir", str(tmp_path / "dump"), "--device", "cpu"], cwd=tmp_path, env=env,
                           capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        if True:
            z = np.load(tmp_path / "dump" / f"scores_{model}_s1.npz")
            ids = [x.trajectory_id for x in rs["val_seen"]]
            assert all(np.allclose(z[t], s, rtol=1e-6, atol=1e-6) for t, s in zip(ids, mine))


def test_safe_check_reports_exact_against_reference_scores(cache, tmp_path):
    """safe-check's comparison logic on synthetic data: references written from a first run give 'exact'."""
    over = {"D1": {"n_epochs": 5}}
    rows = N.safe_check(cache, tmp_path / "a", ("D1", "D4"), (0,), reference_root=tmp_path / "none", overrides=over,
                        layer=3, log=quiet)
    assert [r["verdict"] for r in rows] == ["no reference file"] * 2 and all(r["n_train"] == 42 for r in rows)
    eps = pd.read_csv(cache / "episodes.csv").set_index("trajectory_id")
    for det, folder in (("D1", "C1_safe_mlp"), ("D4", "C3_cosine_knn")):
        d = ds.load_eval_input(tmp_path / "a" / f"{det}_seed0.scores.npz")
        ref = tmp_path / "ref" / folder
        ref.mkdir(parents=True)
        pd.DataFrame({"trajectory_id": d.trajectory_ids, "failure": d.labels.astype(int),
                      "task_id": eps.loc[d.trajectory_ids].task_id.to_numpy(),
                      "score_max_by_tms": [float(np.max(s[:h])) for s, h in zip(d.step_scores, d.horizons)]}
                     ).to_csv(ref / "scores_seen_val_s0.csv", index=False)
    rows = N.safe_check(cache, tmp_path / "b", ("D1", "D4"), (0,), reference_root=tmp_path / "ref", overrides=over,
                        layer=3, log=quiet)
    assert [r["verdict"] for r in rows] == ["exact", "exact"] and all(r["delta_roc_auc"] == 0 for r in rows)
    assert all(r["n_seen_val"] == 28 for r in rows)


# ------------------------------------------------------------------------------------------- CLI and Slurm
V1_NAMES = ["emb"] + [f"block{i:02d}" for i in range(1, 32)] + ["block32_postnorm", "block32_prenorm"]


@pytest.fixture(scope="module")
def cache34(tmp_path_factory):
    """34 layers like cache v1, so the locked detector settings (L12/L31/L32, L3+L21+L31, EM 1-20 / LATE 27-33) run."""
    return make_synthetic_cache(tmp_path_factory.mktemp("n3_cache34") / "v1", n_layers=34, dim=4, signal_layer=31,
                                layer_names=V1_NAMES, pools=("mean",), episodes_per_task=6, min_len=6, max_len=10)


def _bash():
    return shutil.which("bash")


def _env(**kw):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM_", "N3_", "SBATCH_"))}
    env.pop("PYTHONDONTWRITEBYTECODE", None)
    return {**env, **kw}


def test_slurm_files_parse_refuse_outside_slurm_and_hold_no_personal_paths(tmp_path):
    for name in ("n3.slurm", "submit_n3.sh"):
        body = (SLURM_DIR / name).read_text()
        assert subprocess.run([_bash(), "-n", str(SLURM_DIR / name)]).returncode == 0
        assert "--account" not in body and "/scratch1" not in body and "/project2" not in body
        assert "$USER" not in body and "id -un" not in body and "%u" not in body
    text = (SLURM_DIR / "n3.slurm").read_text()
    assert "PYTHONDONTWRITEBYTECODE=1" in text and "N3_PYTHON" in text and "LOCAL_LOG" in text
    for f in (REPO / "failure_prob" / "engine" / "n3.py", REPO / "failure_prob" / "engine" / "safe_adapter.py",
              REPO / "scripts" / "n3.py", REPO / "docs" / "n3.md", REPO / "experiments" / "manifests" / "N3.yaml"):
        body = f.read_text()
        assert "/scratch1" not in body and "/project2" not in body and "yzhao" not in body
    r = subprocess.run([_bash(), str(SLURM_DIR / "n3.slurm")], env=_env(), capture_output=True, text=True,
                       cwd=tmp_path)
    assert r.returncode != 0 and "never run this on a login node" in r.stderr


def _slurm(tmp_path, cache, **kw):
    base = dict(SLURM_JOB_ID="7", SLURM_SUBMIT_DIR=str(REPO), SLURM_CPUS_PER_TASK="1", N3_PYTHON=sys.executable,
                N3_CACHE_DIR=str(cache), N3_OUT=str(tmp_path / "out"), TMPDIR=str(tmp_path), PYTHONPATH=str(REPO),
                N3_THREADS="1")
    return subprocess.run([_bash(), str(SLURM_DIR / "n3.slurm")], env=_env(**{**base, **kw}), capture_output=True,
                          text=True, timeout=1800)


def test_carc_scripts_are_executable():
    for name in ("n3.slurm", "submit_n3.sh"):
        assert os.access(SLURM_DIR / name, os.X_OK), name
        r = subprocess.run(["git", "-C", str(REPO), "ls-files", "-s", f"scripts/carc/{name}"], capture_output=True,
                           text=True)
        if r.stdout.strip():                                                # tracked: the index must say 100755
            assert r.stdout.split()[0] == "100755", r.stdout


def test_slurm_unseen_jobs_refuse_without_the_unlock(cache, tmp_path):
    r = _slurm(tmp_path, cache, N3_TEST="unseen", N3_GROUP="layers")
    assert r.returncode != 0 and "N3_ALLOW_UNSEEN=1" in r.stdout + r.stderr
    r = _slurm(tmp_path, cache, N3_TEST="unseen", N3_GROUP="layers", N3_ALLOW_UNSEEN="1",
               N3_CONFIRM="0123456789abcdef")
    assert r.returncode == 5 and "REFUSED" in r.stdout and "N3_CONFIRM does not match" in r.stdout
    r = _slurm(tmp_path, cache, N3_TEST="unseen", N3_MODE="aggregate", N3_ALLOW_UNSEEN="1",
               N3_CONFIRM="0123456789abcdef")
    assert r.returncode == 5
    assert not (tmp_path / "out").exists()


def test_slurm_dry_run_end_to_end_with_the_locked_settings(cache34, tmp_path):
    """Every group job and the aggregate through n3.slurm with a fake Slurm environment, the LOCKED detector settings
    on a 34-layer synthetic cache (seed 0, 50 resamples); then a rerun of a group reuses its rows."""
    for g in N.GROUP_ORDER:
        r = _slurm(tmp_path, cache34, N3_TEST="dry-run", N3_HELDOUT_TASK="4", N3_GROUP=g, N3_SEEDS="0",
                   N3_BOOTSTRAP="50", SLURM_MEM_PER_NODE="65536")
        assert r.returncode == 0, g + r.stdout[-3000:] + r.stderr[-3000:]
        assert "PYTHONDONTWRITEBYTECODE=1" in r.stdout and f"group {g} complete" in r.stdout
    r = _slurm(tmp_path, cache34, N3_TEST="dry-run", N3_HELDOUT_TASK="4", N3_GROUP="layers", N3_SEEDS="0",
               N3_BOOTSTRAP="50")
    assert r.returncode == 0 and "already complete (same commit and config)" in r.stdout
    r = _slurm(tmp_path, cache34, N3_TEST="dry-run", N3_HELDOUT_TASK="4", N3_MODE="aggregate", N3_SEEDS="0",
               N3_BOOTSTRAP="50")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    out = tmp_path / "out"
    assert (out / N.COMPLETE).exists()
    s = pd.read_csv(out / "stats" / "summary.csv")
    assert len(s) == 10 and not s.temporary.any()                           # the locked settings, not TEMPORARY
    conf = json.loads((N.det_dir(out, "A1") / "config.json").read_text())
    assert conf["layer"] == 32 and conf["settings"]["probe_settings"] == L.B6_SETTINGS
    assert json.loads((N.det_dir(out, "F-3") / "config.json").read_text())["layers"] == [3, 21, 31]
    sel = json.loads((out / "eml" / "selection.json").read_text())
    assert 1 <= sel["em_layer"] <= 20 and 27 <= sel["late_layer"] <= 33
    r = _slurm(tmp_path, cache34, N3_TEST="dry-run", N3_HELDOUT_TASK="4", N3_GROUP="avg", N3_SEEDS="0")
    assert r.returncode == 5 and "COMPLETE" in r.stdout


def test_slurm_job_refuses_a_group_without_enough_memory(cache, tmp_path):
    r = _slurm(tmp_path, cache, N3_TEST="dry-run", N3_HELDOUT_TASK="4", N3_GROUP="safe", SLURM_MEM_PER_NODE="8000")
    assert r.returncode != 0 and "needs about 24 GB" in r.stdout + r.stderr and not (tmp_path / "out").exists()


def test_submit_script_sizes_groups_keeps_four_running_and_chains_the_aggregate(tmp_path):
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "sbatch").write_text('#!/bin/bash\necho "$*" >> "$SBATCH_LOG"\n'
                                 'n=$(wc -l < "$SBATCH_LOG"); echo "$((7000 + n));cluster"\n')
    (fake / "sbatch").chmod(0o755)
    env = _env(PATH=f"{fake}:{os.environ['PATH']}", SBATCH_LOG=str(tmp_path / "calls"), N3_PYTHON="py",
               N3_CACHE_DIR="c", N3_OUT="o")
    script = str(SLURM_DIR / "submit_n3.sh")
    r = subprocess.run([_bash(), script, "--test", "dry-run", "--heldout-task", "4", "--compare-loto", "a b",
                        "--exclude", "nA,nB"], env=env, capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    calls = (tmp_path / "calls").read_text().splitlines()
    assert len(calls) == 6 and list(N.GROUP_ORDER) == ["eml", "safe", "layers", "avg", "F3"]
    for g, c in zip(N.GROUP_ORDER, calls):
        assert f"N3_GROUP={g}" in c and "N3_TEST=dry-run,N3_HELDOUT_TASK=4" in c and "--exclude=nA,nB" in c
        assert "--account" not in c and c.endswith("scripts/carc/n3.slurm")
    assert all("--dependency" not in c for c in calls[:4])                 # at most 4 at once ...
    assert "--dependency=afterany:7004" in calls[4]                         # ... F3 after avg
    assert "--mem=16G" in calls[0] and "--time=12:00:00" in calls[0] and "--cpus-per-task=4" in calls[0]   # eml
    assert "--mem=32G" in calls[1] and "--cpus-per-task=8" in calls[1]       # safe
    assert "N3_MODE=aggregate" in calls[5] and "--dependency=afterany:7001:7002:7003:7004:7005" in calls[5]
    assert not any("safe_lstm" in c for c in calls)
    r = subprocess.run([_bash(), script, "--test", "dry-run", "--heldout-task", "4", "--groups", "safe_lstm",
                        "--dry-run"], env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "dropped" in r.stderr
    r = subprocess.run([_bash(), script, "--test", "unseen"], env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "N3_CONFIRM" in r.stderr
    r = subprocess.run([_bash(), script, "--test", "unseen"], env={**env, "N3_CONFIRM": "ab" * 8},
                       capture_output=True, text=True)
    assert r.returncode != 0 and "full 64-hex" in r.stderr                  # a prefix is not enough
    r = subprocess.run([_bash(), script, "--test", "unseen", "--no-eml", "--dry-run"], env=env, capture_output=True,
                       text=True)
    assert r.returncode == 0 and "N3_NO_EML=1" in r.stdout and "N3_GROUP=eml" not in r.stdout
    r = subprocess.run([_bash(), script, "--test", "unseen", "--dry-run"], env=env, capture_output=True, text=True)
    assert r.returncode == 0 and "N3_TEST=unseen,N3_ALLOW_UNSEEN=1" in r.stdout and "afterany" in r.stdout
    r = subprocess.run([_bash(), script, "--safe-check", "--dry-run"], env=env, capture_output=True, text=True)
    assert r.returncode == 0 and "N3_MODE=safe-check" in r.stdout
    r = subprocess.run([_bash(), script, "--test", "dry-run"], env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "--heldout-task" in r.stderr
    assert len((tmp_path / "calls").read_text().splitlines()) == 6         # dry runs submitted nothing


def test_cli_groups_and_argument_errors(tmp_path):
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "n3.py"), "groups"], capture_output=True, text=True,
                       env=_env(PYTHONPATH=str(REPO)))
    assert r.returncode == 0 and "0 eml EMLF3 EMLscore" in r.stdout and "2 layers A1 F-L F-M" in r.stdout
    assert "safe_lstm" not in r.stdout and "D3" not in r.stdout
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "n3.py"), "run", "--test", "dry-run", "--group",
                        "layers", "--cache", str(tmp_path), "--out", str(tmp_path)], capture_output=True, text=True,
                       env=_env(PYTHONPATH=str(REPO)))
    assert r.returncode == 2 and "heldout-task" in r.stderr
