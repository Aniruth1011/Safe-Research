#!/usr/bin/env python
"""N3: the locked final evaluation on the unseen tasks (docs/n3.md; spec docs/n3_preregistration.md).

    # dry-run: a held-out SEEN task stands in for unseen_test (unseen_test is never read)
    python scripts/n3.py run --test dry-run --heldout-task 4 --group eml|safe|layers|avg|F3 \
        --cache <cache>/v1 --out <dry-run folder>
    python scripts/n3.py aggregate --test dry-run --heldout-task 4 --out <dry-run folder> \
        [--compare-loto <LOTO folder> [<EM+L folder>]]

    # the real N3 (once; Akash's account, after the unlock)
    N3_CONFIRM=<full sha256 of docs/n3_preregistration.md, recorded at sign-off> \
        python scripts/n3.py run --test unseen --allow-unseen --group <group> --cache ... --out <N3 folder>
    N3_CONFIRM=... python scripts/n3.py aggregate --test unseen --allow-unseen --out <N3 folder>

    # SAFE adapter validation on the C1-C3 protocol (train split -> seen_val), real data on CARC
    python scripts/n3.py safe-check --cache <cache>/v1 --out <folder> [--detectors D1,D4] [--seeds 0 1 2]
    python scripts/n3.py groups                      # array index -> group

Exit codes: 2 bad arguments, 4 aggregate with missing groups, 5 refused by the unseen guard or the lock,
75 a read from the file system stalled (resubmit unchanged).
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
EXIT_GUARD, EXIT_INCOMPLETE, EXIT_STALLED = 5, 4, 75
DROPPED_GROUPS = ("safe_lstm",)   # = failure_prob.engine.n3.DROPPED (kept here so the refusal needs no engine import)


def log(msg: str) -> None:
    print(f"[{datetime.now().astimezone().isoformat(timespec='seconds')}] {msg}", flush=True)


def _on_sigterm(signum, frame):
    log(f"received signal {signum} (cancelled or out of time); no COMPLETE marker will be written")
    faulthandler.dump_traceback(all_threads=True)
    raise SystemExit(128 + signum)


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from a checkout without `pip install -e`


def _common(p) -> None:
    p.add_argument("--test", required=True, choices=["dry-run", "unseen"])
    p.add_argument("--heldout-task", type=int, default=None, help="dry-run: the seen task standing in for unseen")
    p.add_argument("--allow-unseen", action="store_true", help="unseen only; also needs N3_CONFIRM")
    p.add_argument("--out", default=os.environ.get("N3_OUT"), help="N3 output folder (default $N3_OUT)")
    p.add_argument("--seeds", type=int, nargs="+", default=None, help="default: protocol.TRAIN_SEEDS (0 1 2)")
    p.add_argument("--no-eml", action="store_true", help="leave out EMLF3 + EMLscore (optional in dry-run; in the unseen run required iff the pre-registration "
                        "says `EM+L status: DROPPED`)")
    p.add_argument("--bootstrap", type=int, default=10000, help="dry-run only: resamples (pre-registered 10000)")
    p.add_argument("--reason", default=os.environ.get("N3_REASON", ""), help="why this (re)submission ($N3_REASON)")
    p.add_argument("--submission", default=os.environ.get("N3_SUBMISSION", ""),
                   help="submission token shared by one submission's jobs ($N3_SUBMISSION)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="one scoring job (detector group)")
    g = r.add_mutually_exclusive_group(required=True)
    g.add_argument("--group", help="eml, safe, layers, avg or F3")
    g.add_argument("--array-index", type=int, help="index into `n3.py groups`")
    _common(r)
    r.add_argument("--cache", default=os.environ.get("N3_CACHE_DIR"), help="cache version folder ($N3_CACHE_DIR)")
    r.add_argument("--threads", type=int, default=None, help="torch threads (default: the group's, as LOTO / C1)")
    r.add_argument("--loader", type=Path, default=None, help="path to collection/load_cache.py (default: this repo's)")
    a = sub.add_parser("aggregate", help="statistics from the score files, then COMPLETE")
    _common(a)
    a.add_argument("--compare-loto", type=Path, nargs="*", default=[],
                   help="dry-run: LOTO output folder(s) whose task<T> rows the N3 scores must equal")
    sub.add_parser("groups", help="print array index -> group")
    sc = sub.add_parser("safe-check", help="SAFE adapter vs the committed C1/C3 seen_val scores (train split only)")
    sc.add_argument("--cache", default=os.environ.get("N3_CACHE_DIR"))
    sc.add_argument("--out", default=os.environ.get("N3_OUT"))
    sc.add_argument("--detectors", default="D1,D4",
                    help="D1, D4 (default) and/or D3 (the LSTM: checked against C2 only; not an N3 detector)")
    sc.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    sc.add_argument("--threads", type=int, default=8, help="torch threads (C1-C3 ran on 8 CPUs)")
    args = ap.parse_args(argv)

    if args.cmd == "run" and args.group in DROPPED_GROUPS:     # before anything else, in every mode
        log(f"REFUSED: group {args.group} (D3, SAFE LSTM) was dropped from the N3 pre-registration before sign-off "
            "(compute time); it is not part of any N3 run")
        return EXIT_GUARD
    if args.cmd in ("run", "aggregate") and args.test == "unseen":
        # The guard comes first: no import of the engine, no file opened, before the unlock is confirmed.
        if not args.allow_unseen:
            log("REFUSED: --test unseen reads unseen_test (the locked final benchmark); pass --allow-unseen and "
                "N3_CONFIRM only for the one real N3 run")
            return EXIT_GUARD
        from failure_prob.engine import n3 as N
        try:
            N.check_unseen_unlock(True, os.environ.get("N3_CONFIRM"), eml=not args.no_eml)
        except N.GuardError as e:
            log(f"REFUSED: {e}")
            return EXIT_GUARD
        if args.bootstrap != 10000 or args.seeds not in (None, [0, 1, 2]):
            log("REFUSED: the unseen run uses the pre-registered seeds 0 1 2 and 10000 resamples")
            return EXIT_GUARD

    from failure_prob.engine import n3 as N
    if args.cmd == "groups":
        for i, grp in enumerate(N.GROUP_ORDER):
            print(i, grp, " ".join(N.GROUPS[grp]))
        return 0
    if not args.out:
        ap.error("--out (or $N3_OUT) is required")
    if args.cmd == "safe-check":
        if not args.cache:
            ap.error("--cache (or $N3_CACHE_DIR) is required")
        import torch
        torch.set_num_threads(args.threads)
        dets = [d.strip() for d in args.detectors.split(",") if d.strip()]
        if not set(dets) <= {"D1", "D3", "D4"}:
            ap.error("--detectors takes D1, D3, D4")
        log(f"safe-check {dets} seeds {args.seeds} ({torch.get_num_threads()} threads)")
        rows = N.safe_check(args.cache, Path(args.out), dets, args.seeds, log=log)
        bad = [r for r in rows if r.get("verdict") in ("FAIL", "REFERENCE HAS OTHER EPISODES")]
        return 1 if bad else 0
    from failure_prob.protocol import TRAIN_SEEDS
    try:
        cfg = N.N3Config(cache_dir=getattr(args, "cache", None), test=args.test, heldout_task=args.heldout_task,
                         allow_unseen=args.allow_unseen, seeds=tuple(args.seeds or TRAIN_SEEDS), eml=not args.no_eml,
                         bootstrap=args.bootstrap)
    except ValueError as e:
        ap.error(str(e))
    if args.cmd == "aggregate":
        try:
            N.aggregate(cfg, Path(args.out), compare_loto=args.compare_loto, reason=args.reason,
                        submission=args.submission, log=log, confirm=os.environ.get("N3_CONFIRM"))
        except N.Incomplete as e:
            for k, v in e.missing.items():
                log(f"MISSING: {k}: {v}")
            log("some groups are incomplete; resubmit them unchanged (completed seeds are reused). No COMPLETE.")
            return EXIT_INCOMPLETE
        except N.GuardError as e:
            log(f"REFUSED: {e}")
            return EXIT_GUARD
        except (ValueError, FileNotFoundError) as e:
            log(f"error: {e}")
            return 2
        log(f"done ({time.time() - T_START:.1f} s since start)")
        return 0
    if not args.cache:
        ap.error("--cache (or $N3_CACHE_DIR) is required")
    try:
        group = N.group_for_index(args.array_index) if args.array_index is not None else args.group
        if group not in cfg.groups:
            raise ValueError(f"unknown group {group!r} (groups: {', '.join(cfg.groups)})")
    except ValueError as e:
        ap.error(str(e))
    from failure_prob.engine.depth_sweep import ReadStalled
    log("importing torch")
    import torch
    torch.set_num_threads(args.threads or N.GROUP_THREADS[group])
    log(f"N3 {args.test} group {group} -> {args.out} (torch {torch.__version__}, {torch.get_num_threads()} threads)")
    kw = {"loader": args.loader} if args.loader else {}
    try:
        N.run_group(cfg, group, Path(args.out), reason=args.reason, submission=args.submission,
                    confirm=os.environ.get("N3_CONFIRM"), log=log, **kw)
    except ReadStalled as e:
        log(f"READ STALLED: {e}. Exiting with code {EXIT_STALLED}; resubmit unchanged (no COMPLETE was written).")
        sys.stdout.flush()
        os._exit(EXIT_STALLED)
    except N.GuardError as e:
        log(f"REFUSED: {e}")
        return EXIT_GUARD
    except (ValueError, FileNotFoundError) as e:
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
