#!/usr/bin/env python
"""Leave-one-task-out (LOTO) over the 7 seen tasks (W1). Protocol and outputs: failure_prob/engine/loto.py, docs/loto.md.

    # one detector, all 7 folds, seeds 0 1 2 (a CARC array task runs one: --array-index $SLURM_ARRAY_TASK_ID)
    python scripts/loto.py run --detector L07|7|avg|F3 --cache <cache>/v1 --out <loto folder> [--seeds 0 1 2]
    python scripts/loto.py run --array-index 34 --cache ... --out ...        # 0-33 = layers, 34 = avg, 35 = F3
    # after all detectors: summary.csv, per_task.csv, paired_vs_L32.csv, loto_depth_curve.png, OOF tables
    python scripts/loto.py aggregate --out <loto folder> [--bootstrap 1000] [--expect 0-33,avg,F3]
    python scripts/loto.py detectors                                          # array index -> detector

Only train and seen_val are read; unseen_test never. The cache's norm_stats/ is never read (fold statistics instead).
Finished (detector, fold, seed) rows are reused, so a rerun computes only what is missing.
Exit codes: 2 bad arguments / configuration, 3 aggregate without matplotlib (tables written), 4 aggregate with
missing rows (tables written for the complete seeds), 75 a read from the file system stalled (rerun the task).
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
    sub.add_parser("detectors", help="print array index -> detector")
    args = ap.parse_args(argv)

    from failure_prob.engine import loto as L
    if args.cmd == "detectors":
        for i, d in enumerate(L.detector_names()):
            print(i, d)
        return 0
    if not args.out:
        ap.error("--out (or $LOTO_OUT) is required")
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
    for name, path in L.aggregate(Path(args.out), reference=args.reference, bootstrap=args.bootstrap, ci=args.ci,
                                  strata=args.strata, plot=plot, log=log).items():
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


if __name__ == "__main__":
    faulthandler.enable()
    if hasattr(signal, "SIGUSR1"):
        faulthandler.register(signal.SIGUSR1, all_threads=True)
    signal.signal(signal.SIGTERM, _on_sigterm)
    sys.exit(main())
