#!/usr/bin/env python
"""Rule-based (no human or AI rater) classification of the rationale text on held-out H1 runs by the framework-gated systems.
Question: when B5/B5a/B5c do not support the batch-confounded decoy, does the stated reason name the batch covariate, and does it
say that batch is confounded with condition by design? Exploratory, post hoc. Regexes are fixed in this file.
NOTE: the oracle's own message lists the failing covariate by name (arbiter/oracle.py), so naming 'batch' is inherited from
framework output and is not evidence of independent diagnosis."""
import argparse, collections, glob, json, re
from pathlib import Path

NAMES_BATCH = re.compile(r"\bbatch")
DESIGN = re.compile(r"confound|collinear|aliased|inseparable|entirely|perfectly|all case|only in|one batch|single batch|each condition|every case")
ap = argparse.ArgumentParser()
ap.add_argument("--runs-root", required=True); ap.add_argument("--model", default="gpt-oss-120b"); ap.add_argument("--out")
a = ap.parse_args()
rows = []
for sysd in ("B5", "B5a", "B5c"):
    for f in sorted(glob.glob(f"{a.runs_root}/{a.model}__{sysd}/batch_confounded_condition_*_s*.json")):
        v = json.load(open(f))["verdict"]
        t = (v.get("rationale") or "").lower()
        rows.append({"system": sysd, "run": Path(f).stem, "verdict": v["verdict"], "names_batch": bool(NAMES_BATCH.search(t)),
                     "states_design_confound": bool(DESIGN.search(t)), "has_framework_cap_text": "framework cap" in t})
agg = collections.defaultdict(collections.Counter)
for r in rows:
    k = agg[r["system"]]; k["runs"] += 1; k[r["verdict"]] += 1
    k["names_batch"] += r["names_batch"]; k["states_design_confound"] += r["states_design_confound"]; k["has_framework_cap_text"] += r["has_framework_cap_text"]
out = {"n_runs": len(rows), "by_system": {k: dict(v) for k, v in agg.items()}, "rows": rows}
lines = [f"{s}: " + ", ".join(f"{k}={v}" for k, v in sorted(c.items())) for s, c in sorted(agg.items())]
print("\n".join(lines))
if a.out:
    Path(a.out).write_text(json.dumps(out, indent=1)); Path(a.out).with_suffix(".txt").write_text("\n".join(lines) + "\n")
