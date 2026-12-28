#!/usr/bin/env python3
"""Component ablation of Phase 2 from stored records, and completion under two readings of rd_clean_replication.

    python 60_phase2_ablation_from_record.py --references phase2_references.json --table phase2_runs_table.csv --runs arbiter_p2out --out FILE

REFERENCES  output of 47_phase2_references.py: every failed check of the framework on the reference claim of each task.
TABLE       final verdict of every run. RUNS  the unpacked Phase 2 run bundles (B5c records give the coordinator verdict).
A task is supported under a configuration if none of the components that the configuration keeps failed. A replication claim
at Tier 2 whose cohorts are disjoint failed the primary test in one cohort. No language model and no data object is used.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path

import numpy as np

ALL = {"primary", "contract", "leave_one_out", "centring", "every_donor", "accessibility", "counting"}
CONFIG = {"donor": {"primary"}, "contract": {"primary", "contract"}, "sensitivity": ALL - {"counting"}, "full": ALL,
          **{f"no_{c}": ALL - {c} for c in ("contract", "leave_one_out", "centring", "every_donor", "accessibility", "counting")}}


def failed(x):
    if x["family"] == "rd_donor_confounding":
        return {"primary", "contract"}
    text = " | ".join(x["oracle_reasons"]); f = set() if x["donor"] else {"primary"}
    for key, c in (("not in every donor", "every_donor"), ("leave-one", "leave_one_out"), ("adjusting", "centring"), ("accessibility", "accessibility")):
        if key in text:
            f.add(c)
    if "replication claimed" in text:
        f.add("counting" if x["family"] == "rd_dependent_replication" else "primary")
    return f


def main() -> int:
    ap = argparse.ArgumentParser()
    for o in ("references", "table", "runs", "out"):
        ap.add_argument(f"--{o}", required=True)
    a = ap.parse_args()
    ref = json.loads(Path(a.references).read_text())["per_task"]
    fam = {t: x["family"] for t, x in ref.items()}; fl = {t: failed(x) for t, x in ref.items()}
    assert all((ref[t]["oracle"] == "supported") == (not fl[t]) for t in ref)
    ctl = [t for t in fam if fam[t].startswith("rd_clean")]; dec = [t for t in fam if t not in ctl and fam[t] != "rd_label_permutation"]
    ok = {c: {t for t in fam if not fl[t] & k} for c, k in CONFIG.items()}; ok["cell"] = {t for t in fam if ref[t]["cell"]}
    out = {"reference_claim": {c: {"false_support": len(s & set(dec)), "completed": len(s & set(ctl)), "by_family": dict(collections.Counter(fam[t] for t in s))} for c, s in ok.items()},
           "stored_coordinator_verdicts": {}, "completion_difference": {}}
    rows = list(csv.DictReader(open(a.table))); rng = np.random.default_rng(20261228)
    for m in sorted({r["model"] for r in rows}):
        co = collections.defaultdict(list)
        for f in sorted((Path(a.runs) / m / "runs" / f"{m}__B5c").glob("*.json")):
            r = json.loads(f.read_text()); co[r["task_id"]].append((r["verdict"] or {}).get("verdict") == "supported" or bool(r["extras"].get("capped")))
        res = {"none": [sum(sum(co[t]) for t in s) for s in (dec, ctl)]}
        for c, s in ok.items():
            res[c] = [sum(sum(co[t]) for t in g if t in s) for g in (dec, ctl)]
        out["stored_coordinator_verdicts"][m] = res
        rate = collections.defaultdict(list)
        for r in rows:
            if r["model"] == m:
                rate[r["system"], r["task_id"]].append(r["verdict"] == "supported")
        rep = {t for t in ctl if fam[t] == "rd_clean_replication"}
        for name, ts, zero in (("reported", ctl, set()), ("shared program counted as common lineage", ctl, rep), ("family left out", [t for t in ctl if t not in rep], set())):
            d = np.array([(0 if t in zero else np.mean(rate["B5", t])) - np.mean(rate["B3", t]) for t in ts])
            b = d[rng.integers(0, len(d), (4000, len(d)))].mean(1)
            out["completion_difference"][f"{m} | {name}"] = [round(100 * float(v), 1) for v in (d.mean(), *np.percentile(b, [2.5, 97.5]))]
    Path(a.out).write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
