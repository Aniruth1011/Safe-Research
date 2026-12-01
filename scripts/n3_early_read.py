"""Early read of finished N3 detector groups (deviation from pre-reg section 7, decided by Akash 2026-11-30).

Uses the runner's own loading and statistics code (n3.load_detector, loto.evaluate_oofs, n3.paired), with the
runner's settings (10,000 resamples, task x outcome strata, bootstrap seed from the run config, A1 first), so the
numbers should equal the aggregate step's for these detectors. Reads only the copied output folder, never the cache.

usage (from the repo root): PYTHONPATH=. python scripts/n3_early_read.py <N3 output folder> <out folder>
Validated on the dry-run output: identical to the aggregate step (max abs diff 0). Kept for the record of the early read;
the reported N3 numbers come from the aggregate step (experiments/results/n3/unseen/stats/).
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from failure_prob.engine import n3 as N
from failure_prob.engine import loto as L

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
GROUPS = ("layers", "avg", "F3")
DETS = ("A1", "F-L", "F-M", "F-A", "F-3")          # A1 first: the resamples are drawn from oofs[0], as in aggregate

rc = json.loads((src / N.RUN_CONFIG).read_text())
prov = rc["provenance"]
digest, stats_cfg = prov["config_digest"], rc["run"]["statistics"]
seeds = tuple(prov["seeds"])
for g in GROUPS:                                     # the aggregate's integrity checks, for the finished groups
    doc = json.loads(N.group_done_path(src, g).read_text())
    assert doc["provenance"]["config_digest"] == digest, g
    assert doc["provenance"]["cache_manifest_sha256"] == prov["cache_manifest_sha256"], g
    for rel, sha in doc["files"].items():
        assert N._sha_file(src / rel) == sha, rel
cfg = SimpleNamespace(seeds=seeds)
oofs = [N.load_detector(src, d, cfg, digest) for d in DETS]
assert set(oofs[0].tasks.tolist()) == set(rc["run"]["test_tasks"]), rc["run"]["test_tasks"]
ev = L.evaluate_oofs(oofs, reference="A1", n_boot=stats_cfg["bootstrap_resamples"], ci=N.DESCRIPTIVE_CI,
                     seed=stats_cfg["bootstrap_seed"], strata=N.STRATA)
rows = []
for o in oofs:
    pts = ev["point"][o.detector]
    r = {"detector": o.detector, "n_episodes": len(o.ids), "n_failures": int(o.labels.sum())}
    for k in ("roc_auc", "roc_auc_taskmean"):
        v = np.array([m[k] for m in pts.values()], np.float64)
        r[f"{k}_mean"] = float(np.nanmean(v))
        r[f"{k}_ci95_low"], r[f"{k}_ci95_high"] = L.percentile_ci(ev["boots"][o.detector][k], N.DESCRIPTIVE_CI)
    for t in sorted(set(o.tasks.tolist())):
        r[f"roc_auc_task{t}"] = float(np.nanmean([m["per_task"][t] for m in pts.values()]))
    rows.append(r)
prim = []
for name, det, ref, metric in N.PRIMARY:
    p = N.paired(ev, det, ref, metric, N.PRIMARY_CI)
    prim.append({"test_id": name, **p, "alpha": N.PRIMARY_ALPHA, "significant": bool(p["p_two_sided"] < N.PRIMARY_ALPHA)})
dst.mkdir(parents=True, exist_ok=True)
note = {"early_read": True, "groups": GROUPS, "detectors": DETS, "git_commit": prov["git_commit"],
        "prereg_sha256": prov["prereg_sha256"], "config_digest": digest, "test": prov["test"],
        "cache_manifest_sha256": prov["cache_manifest_sha256"]}
pd.DataFrame(rows).assign(**{k: str(v) for k, v in note.items()}).to_csv(dst / "early_summary.csv", index=False)
pd.DataFrame(prim).assign(**{k: str(v) for k, v in note.items()}).to_csv(dst / "early_primary.csv", index=False)
print(json.dumps(note))
for r in rows:
    print(f"{r['detector']:5s} pooled {100*r['roc_auc_mean']:.1f} [{100*r['roc_auc_ci95_low']:.1f}, "
          f"{100*r['roc_auc_ci95_high']:.1f}]  task-mean {100*r['roc_auc_taskmean_mean']:.1f} "
          f"[{100*r['roc_auc_taskmean_ci95_low']:.1f}, {100*r['roc_auc_taskmean_ci95_high']:.1f}]  "
          + " ".join(f"t{k[12:]} {100*v:.1f}" for k, v in r.items() if k.startswith("roc_auc_task") and k[12:].isdigit()))
for p in prim:
    print(f"{p['test_id']}: {p['detector']} vs {p['reference']} {p['metric']}: {p['delta_pp']:+.2f} pp "
          f"97.5% CI [{p['ci_low_pp']:+.2f}, {p['ci_high_pp']:+.2f}] p {p['p_two_sided']:.4f} sig {p['significant']}")
