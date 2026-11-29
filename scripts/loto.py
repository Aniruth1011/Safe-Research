#!/usr/bin/env python
"""Leave-one-task-out (LOTO) over the 7 seen tasks (W1). Protocol and outputs: failure_prob/engine/loto.py, docs/loto.md.

    # one detector, all 7 folds, seeds 0 1 2 (a CARC array task runs one: --array-index $SLURM_ARRAY_TASK_ID)
    python scripts/loto.py run --detector L07|7|avg|F3 --cache <cache>/v1 --out <loto folder> [--seeds 0 1 2]
    python scripts/loto.py run --array-index 34 --cache ... --out ...        # 0-33 = layers, 34 = avg, 35 = F3
    # after all detectors: summary.csv, per_task.csv, paired_vs_L32.csv, loto_depth_curve.png, OOF tables
    python scripts/loto.py aggregate --out <loto folder> [--bootstrap 1000] [--expect 0-33,avg,F3]
    python scripts/loto.py detectors                                          # array index -> detector

    # EM+L second pass (failure_prob/engine/loto_emL.py, docs/loto.md "EM+L (second pass)"), in its own --out folder:
    python scripts/loto.py eml-inner --layer 12 | --array-index 0-26 --cache ... --out <eml folder>   # 1 candidate
    python scripts/loto.py eml-select --out <eml folder>                      # em*(k), late*(k) per outer fold
    python scripts/loto.py eml-run --combiner EMLF3|EMLscore | --array-index 0|1 --cache ... --out <eml folder>
    python scripts/loto.py aggregate --out <eml folder> --base-out <loto folder> --expect EMLF3,EMLscore
    python scripts/loto.py eml-candidates                                     # inner / run array indices

Only train and seen_val are read; unseen_test never. The cache's norm_stats/ is never read (fold statistics instead).
Finished (detector, fold, seed) rows are reused, so a rerun computes only what is missing.
Exit codes: 2 bad arguments / configuration, 3 aggregate without matplotlib (tables written), 4 aggregate with
missing rows (tables written for the complete seeds) or eml-select with missing inner results, 75 a read from the
file system stalled (rerun the task).
"""
from __future__ import annotations

import argparse
import faulthandler
import os
import signal
import sys
import time
from datetime import datetime
from pathlib import Path

T_START = time.time()
EXIT_STALLED = 75


def log(msg: str) -> None:
    print(f"[{datetime.now().astimezone().isoformat(timespec='seconds')}] {msg}", flush=True)


def _on_sigterm(signum, frame):
    log(f"received signal {signum} (cancelled or out of time); stack follows; no further rows will be written")
    faulthandler.dump_traceback(all_threads=True)
    raise SystemExit(128 + signum)


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from a checkout without `pip install -e`


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="one detector, all folds and seeds")
    g = r.add_mutually_exclusive_group(required=True)
    g.add_argument("--detector", help="layer index (7 or L07), 'avg' or 'F3'")
    g.add_argument("--array-index", type=int, help="0-33 = layers L00-L33, 34 = avg, 35 = F3")
    r.add_argument("--cache", default=os.environ.get("LOTO_CACHE_DIR"),
                   help="cache version folder (default $LOTO_CACHE_DIR)")
    r.add_argument("--out", default=os.environ.get("LOTO_OUT"), help="LOTO output folder (default $LOTO_OUT)")
    r.add_argument("--pool", default="mean", choices=["mean", "first", "last"])
    r.add_argument("--seeds", type=int, nargs="+", default=None, help="default: protocol.TRAIN_SEEDS (0 1 2)")
    r.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "0")) or None)
    r.add_argument("--loader", type=Path, default=None, help="path to collection/load_cache.py (default: this repo's)")
    r.add_argument("--overwrite", action="store_true", help="redo rows that already exist (moved aside, not deleted)")
    a = sub.add_parser("aggregate", help="tables, paired comparisons and the LOTO depth curve")
    a.add_argument("--out", default=os.environ.get("LOTO_OUT"), help="LOTO output folder (default $LOTO_OUT)")
    a.add_argument("--reference", default="L32", help="detector the paired bootstrap compares against (default L32)")
    a.add_argument("--bootstrap", type=int, default=int(os.environ.get("LOTO_BOOTSTRAP", "1000")),
                   help="resamples (default $LOTO_BOOTSTRAP or 1000; 0 = no CIs)")
    a.add_argument("--ci", type=float, default=0.95)
    a.add_argument("--strata", default="task_outcome", choices=["task_outcome", "outcome"],
                   help="bootstrap strata: task x outcome (default) or outcome only (the depth sweep's scheme)")
    a.add_argument("--no-plot", action="store_true")
    a.add_argument("--expect", default=None, help="e.g. 0-33,avg,F3: list missing rows and exit 4 if any")
    a.add_argument("--base-out", type=Path, default=None,
                   help="another LOTO folder (the first pass) whose detector folders are included, read only")
    a.add_argument("--base-detectors", default=None, help="which of --base-out's detectors (default: all)")
    sub.add_parser("detectors", help="print array index -> detector")
    ei = sub.add_parser("eml-inner", help="EM+L: inner pair models + inner AUCs of one candidate layer")
    g = ei.add_mutually_exclusive_group(required=True)
    g.add_argument("--layer", type=int, help="candidate layer (1-20 or 27-33)")
    g.add_argument("--array-index", type=int, help="0-19 = L1-L20, 20-26 = L27-L33")
    _run_options(ei)
    es = sub.add_parser("eml-select", help="EM+L: choose em*(k) and late*(k) per outer fold from the inner results")
    es.add_argument("--out", default=os.environ.get("LOTO_OUT"), help="EM+L output folder (default $LOTO_OUT)")
    es.add_argument("--seeds", type=int, nargs="+", default=None, help="default: protocol.TRAIN_SEEDS (0 1 2)")
    er = sub.add_parser("eml-run", help="EM+L: one combiner (EMLF3 or EMLscore), all outer folds and seeds")
    g = er.add_mutually_exclusive_group(required=True)
    g.add_argument("--combiner", help="EMLF3 or EMLscore")
    g.add_argument("--array-index", type=int, help="0 = EMLF3, 1 = EMLscore")
    _run_options(er)
    er.add_argument("--base-out", type=Path, default=os.environ.get("LOTO_BASE_OUT") or None,
                    help="first-pass LOTO folder (default $LOTO_BASE_OUT), only read to record whether EMLscore's "
                         "per-layer probes reproduce its L{l} detectors")
    sub.add_parser("eml-candidates", help="print EM+L array indices")
    args = ap.parse_args(argv)

    from failure_prob.engine import loto as L
    if args.cmd == "detectors":
        for i, d in enumerate(L.detector_names()):
            print(i, d)
        return 0
    if args.cmd == "eml-candidates":
        from failure_prob.engine import loto_emL as E
        for i, l in enumerate(E.CANDIDATES):
            print(f"inner {i} L{l:02d} {'EM' if l in E.EM_LAYERS else 'LATE'}")
        for i, c in enumerate(E.COMBINERS):
            print(f"run {i} {c}")
        return 0
    if not args.out:
        ap.error("--out (or $LOTO_OUT) is required")
    if args.cmd.startswith("eml-"):
        return _eml(ap, args)
    if args.cmd == "run":
        if not args.cache:
            ap.error("--cache (or $LOTO_CACHE_DIR) is required")
        from failure_prob.engine.depth_sweep import ReadStalled
        from failure_prob.protocol import TRAIN_SEEDS
        try:
            det = L.detector_for_index(args.array_index) if args.array_index is not None else L.parse_detector(args.detector)
        except ValueError as e:
            ap.error(str(e))
        log("importing torch")
        import torch
        if args.threads:
            torch.set_num_threads(args.threads)
        cfg = L.LotoConfig(cache_dir=str(args.cache), pool=args.pool,
                           seeds=tuple(args.seeds) if args.seeds else tuple(TRAIN_SEEDS))
        log(f"LOTO run {det} -> {Path(args.out) / det} (torch {torch.__version__}, {torch.get_num_threads()} threads)")
        kw = {"loader": args.loader} if args.loader else {}
        try:
            L.run_detector(cfg, det, Path(args.out), overwrite=args.overwrite, log=log, **kw)
        except ReadStalled as e:
            log(f"READ STALLED: {e}. Exiting with code {EXIT_STALLED}; rerun this detector, maybe on another node.")
            sys.stdout.flush()
            os._exit(EXIT_STALLED)
        except (ValueError, FileNotFoundError, PermissionError) as e:
            log(f"error: {e}")
            return 2
        log(f"done ({time.time() - T_START:.1f} s since start)")
        return 0
    plot = not args.no_plot
    if plot:
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            plot = False
            log("matplotlib is not installed here: writing the tables only")
    extra = []
    if args.base_out:
        base = Path(args.base_out)
        names = L.parse_detectors(args.base_detectors) if args.base_detectors else \
            sorted(p.parent.name for p in base.glob("*/config.json"))
        extra = [base / n for n in names]
        log(f"including {len(extra)} detector folder(s) from {base} (read only)")
    for name, path in L.aggregate(Path(args.out), reference=args.reference, bootstrap=args.bootstrap, ci=args.ci,
                                  strata=args.strata, plot=plot, log=log, extra_dirs=extra).items():
        log(f"{name}: {path}")
    if args.expect:
        gaps = L.missing(Path(args.out), L.parse_detectors(args.expect))
        if gaps:
            for det, rows in gaps.items():
                log(f"MISSING: {det}: {', '.join(rows)}")
            log(f"{len(gaps)} detector(s) incomplete; rerun them (completed rows are reused)")
            return 4
        log(f"all expected detectors complete ({args.expect})")
    if not args.no_plot and not plot:
        return 3
    return 0


def _run_options(p) -> None:
    p.add_argument("--cache", default=os.environ.get("LOTO_CACHE_DIR"),
                   help="cache version folder (default $LOTO_CACHE_DIR)")
    p.add_argument("--out", default=os.environ.get("LOTO_OUT"), help="EM+L output folder (default $LOTO_OUT)")
    p.add_argument("--pool", default="mean", choices=["mean", "first", "last"])
    p.add_argument("--seeds", type=int, nargs="+", default=None, help="default: protocol.TRAIN_SEEDS (0 1 2)")
    p.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "0")) or None)
    p.add_argument("--loader", type=Path, default=None, help="path to collection/load_cache.py (default: this repo's)")
    p.add_argument("--overwrite", action="store_true", help="redo rows that already exist (moved aside, not deleted)")


def _eml(ap, args) -> int:
    """eml-inner / eml-select / eml-run."""
    from failure_prob.engine import loto as L
    from failure_prob.engine import loto_emL as E
    from failure_prob.engine.depth_sweep import ReadStalled
    from failure_prob.protocol import TRAIN_SEEDS
    seeds = tuple(args.seeds) if args.seeds else tuple(TRAIN_SEEDS)
    if args.cmd == "eml-select":
        try:
            E.run_selection(Path(args.out), seeds, log=log)
        except E.Incomplete as e:
            for layer, gaps in sorted(e.missing.items()):
                log(f"MISSING: inner L{layer:02d}: {', '.join(gaps)}")
            log(f"{len(e.missing)} candidate layer(s) incomplete; rerun their eml-inner tasks (completed pairs are "
                "reused)")
            return 4
        except (ValueError, FileNotFoundError) as e:
            log(f"error: {e}")
            return 2
        log(f"selection written to {Path(args.out) / E.SELECTION_DIR}")
        return 0
    if not args.cache:
        ap.error("--cache (or $LOTO_CACHE_DIR) is required")
    try:
        if args.cmd == "eml-inner":
            what = E.candidate_for_index(args.array_index) if args.array_index is not None else int(args.layer)
            if what not in E.CANDIDATES:
                raise ValueError(f"layer {what} is not an EM+L candidate ({E.EM_LAYERS[0]}-{E.EM_LAYERS[-1]}, "
                                 f"{E.LATE_LAYERS[0]}-{E.LATE_LAYERS[-1]})")
        else:
            what = E.combiner_for_index(args.array_index) if args.array_index is not None else \
                L.parse_detector(args.combiner)
            if what not in E.COMBINERS:
                raise ValueError(f"--combiner must be one of {E.COMBINERS}")
    except ValueError as e:
        ap.error(str(e))
    log("importing torch")
    import torch
    if args.threads:
        torch.set_num_threads(args.threads)
    cfg = L.LotoConfig(cache_dir=str(args.cache), pool=args.pool, seeds=seeds)
    log(f"{args.cmd} {what} -> {args.out} (torch {torch.__version__}, {torch.get_num_threads()} threads)")
    kw = {"loader": args.loader} if args.loader else {}
    try:
        if args.cmd == "eml-inner":
            E.run_inner_layer(cfg, what, Path(args.out), overwrite=args.overwrite, log=log, **kw)
        else:
            E.run_combiner(cfg, what, Path(args.out), overwrite=args.overwrite, log=log, base_out=args.base_out, **kw)
    except ReadStalled as e:
        log(f"READ STALLED: {e}. Exiting with code {EXIT_STALLED}; rerun this task, maybe on another node.")
        sys.stdout.flush()
        os._exit(EXIT_STALLED)
    except (ValueError, FileNotFoundError, PermissionError) as e:
        log(f"error: {e}")
        return 2
    log(f"done ({time.time() - T_START:.1f} s since start)")
    return 0


if __name__ == "__main__":
    faulthandler.enable()
    if hasattr(signal, "SIGUSR1"):
        faulthandler.register(signal.SIGUSR1, all_threads=True)
    signal.signal(signal.SIGTERM, _on_sigterm)
    sys.exit(main())
