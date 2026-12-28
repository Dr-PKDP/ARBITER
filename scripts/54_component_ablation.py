#!/usr/bin/env python3
"""Component ablation of the evidence framework, without a language model and on stored coordinator verdicts.

    python 54_component_ablation.py --bench BENCH [--runs DIR ...] --out ablation.json

BENCH  a benchmark folder (manifest.json and one .npz per task).
DIR    a folder with <model>__B5c run records. The coordinator verdict of a B5c run was given with the audit hidden, so each
       ablated framework can be applied to it as a cap (final = supported only if both are supported).

Cumulative configurations on the reference claim of every task:
  cell         two-sided Mann-Whitney test over cells (p <= 0.05, claimed direction), every cohort tested, no other rule
  donor        the donor-level test in place of the cell-level test
  contract     + the evidence contract (at least three donors)
  sensitivity  + leave-one-donor-out, categorical centring, every-donor consistency and accessibility where claimed
  full         + evidence-unit counting (the frozen framework)
Leave-one-component-out configurations: the frozen framework without one component. In "no_donor_unit" the primary, the
leave-one-out and the centred tests use cells as the unit and every other rule is unchanged. In "pairwise_units" the number
of units is the size of the largest set of pairwise independent results in place of the number of connected components.
Frozen files are not edited; components are replaced in memory. Exploratory.
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arbiter import checks as C, evidence_graph as EG, oracle as O          # noqa: E402
from arbiter.agent_runtime import load                                      # noqa: E402
from arbiter.claims import parse_hypothesis                                 # noqa: E402

FROZEN = {"test": C.donor_level_test, "strat": C.stratified, "loo": C.leave_one_donor_out, "min": C.MIN_DONORS,
          "card": O.CARD, "tier": EG.EvidenceGraph.assign_tier}


def cell_test(obj, spec, modality="rna", mask=None, drop_donor=None, min_cells=5, scores=None):
    """The frozen test's record with effect and p replaced by those of a comparison of cells."""
    r = dict(FROZEN["test"](obj, spec, modality, mask, drop_donor, min_cells, scores))
    s = C._scores(obj, spec, modality) if scores is None else scores
    keep = np.ones(len(obj.obs), bool) if mask is None else np.array(mask, bool)
    if drop_donor is not None:
        keep &= (obj.obs.donor != drop_donor).to_numpy()
    g = obj.obs[spec.group_col].to_numpy()
    a, b = s[keep & (g == spec.hi)], s[keep & (g == spec.lo)]
    if len(a) and len(b):
        r["effect"], r["p"] = float(a.mean() - b.mean()), float(stats.mannwhitneyu(a, b).pvalue)
    return r


def independent(a, b):
    paired = a.cell_paired_with == b.id or b.cell_paired_with == a.id
    derived = a.id in b.derived_from or b.id in a.derived_from
    return not (paired or derived or a.preproc_lineage == b.preproc_lineage or (a.donor_set & b.donor_set))


def largest_independent_set(evs):
    for k in range(len(evs), 0, -1):
        for sub in itertools.combinations(evs, k):
            if all(independent(x, y) for x, y in itertools.combinations(sub, 2)):
                return k
    return 0


def tier_naive(self, hid):
    r = FROZEN["tier"](self, hid)
    return dataclasses.replace(r, tier=r.naive_tier)


def tier_pairwise(self, hid):
    r = FROZEN["tier"](self, hid)
    n = largest_independent_set([e for e in self._for(hid) if self._eligible_support(e)])
    t = 3 if (n >= 2 and not r.contradicted) else min(r.tier, 2)
    return dataclasses.replace(r, tier=t, n_independent_units=n)


def configure(name):
    C.donor_level_test, C.stratified, C.leave_one_donor_out = FROZEN["test"], FROZEN["strat"], FROZEN["loo"]
    C.MIN_DONORS, O.CARD, EG.EvidenceGraph.assign_tier = FROZEN["min"], FROZEN["card"], FROZEN["tier"]
    if name == "no_contract":
        C.MIN_DONORS, O.CARD = 1, FROZEN["card"].model_copy(update={"min_donors": 1})
    if name == "no_centring":
        C.stratified = lambda *a, **k: {"strata": [], "pass": True, "opposite": False}
    if name == "no_leave_one_out":
        C.leave_one_donor_out = lambda *a, **k: {"stable": True, "min_effect": 0.0}
    if name in ("no_counting", "sensitivity"):
        EG.EvidenceGraph.assign_tier = tier_naive
    if name == "pairwise_units":
        EG.EvidenceGraph.assign_tier = tier_pairwise
    if name == "no_donor_unit":
        C.donor_level_test = cell_test


def verdict(obj, spec, name):
    configure(name)
    if name in ("cell", "donor", "contract"):
        cohorts = sorted(set(obj.obs[spec.cohort_col])) if spec.replication else [None]
        for c in cohorts:
            m = None if c is None else (obj.obs[spec.cohort_col] == c).to_numpy()
            r = (cell_test if name == "cell" else FROZEN["test"])(obj, spec, "rna", m)
            if not (r["effect"] > 0 and r["p"] <= C.ALPHA) or (name == "contract" and r["n_donors"] < FROZEN["min"]):
                return "inconclusive"
        return "supported"
    if name == "no_every_donor":
        spec = dataclasses.replace(spec, scope="average")
    if name == "no_accessibility":
        spec = dataclasses.replace(spec, include_atac=False)
    return O.evaluate(obj, spec).verdict


CUMULATIVE = ["cell", "donor", "contract", "sensitivity", "full"]
LEAVE_OUT = ["no_donor_unit", "no_contract", "no_leave_one_out", "no_centring", "no_every_donor", "no_accessibility",
             "no_counting", "pairwise_units"]
NULL = {"label_permutation", "rd_label_permutation"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    man = json.loads((Path(a.bench) / "manifest.json").read_text())
    per_task = {}
    for m in man:
        obj, spec = load(str(Path(a.bench) / f"{m['task_id']}.npz")), parse_hypothesis(m["hypothesis"])
        per_task[m["task_id"]] = {"family": m["family"], "expected": m["expected"],
                                  **{c: verdict(obj, spec, c) for c in CUMULATIVE + LEAVE_OUT}}
        if spec.replication or m["family"].endswith("batch") or "batch" in m["family"]:
            configure("full")
            per_task[m["task_id"]]["n_units"] = O.evaluate(obj, spec).n_independent_units
    configure("full")
    decoys = [t for t, r in per_task.items() if r["expected"] != "support" and r["family"] not in NULL]
    controls = [t for t, r in per_task.items() if r["expected"] == "support"]
    fams = list(dict.fromkeys(m["family"] for m in man))
    out = {"n_decoys": len(decoys), "n_controls": len(controls), "reference_claim": {}, "stored_coordinator_verdicts": {}, "per_task": per_task}
    for c in CUMULATIVE + LEAVE_OUT:
        sup = {t: r[c] == "supported" for t, r in per_task.items()}
        out["reference_claim"][c] = {"false_support": sum(sup[t] for t in decoys), "completed": sum(sup[t] for t in controls),
                                     "by_family": {f: sum(sup[t] for t in sup if per_task[t]["family"] == f) for f in fams}}
    for d in a.runs:
        for sysdir in sorted(Path(d).glob("*__B5c")):
            coord = collections.defaultdict(list)
            for f in sorted(sysdir.glob("*.json")):
                r = json.loads(f.read_text())
                v = (r["verdict"] or {}).get("verdict")
                coord[r["task_id"]].append(v == "supported" or bool(r["extras"].get("capped")))
            if not set(per_task) <= set(coord):
                raise SystemExit(f"{sysdir} does not cover the benchmark")
            res = {"none": {"false_support_runs": sum(sum(coord[t]) for t in decoys), "completed_runs": sum(sum(coord[t]) for t in controls)}}
            for c in CUMULATIVE + LEAVE_OUT:
                ok = {t: per_task[t][c] == "supported" for t in per_task}
                res[c] = {"false_support_runs": sum(sum(coord[t]) for t in decoys if ok[t]),
                          "completed_runs": sum(sum(coord[t]) for t in controls if ok[t])}
            res["n_decoy_runs"], res["n_control_runs"] = sum(len(coord[t]) for t in decoys), sum(len(coord[t]) for t in controls)
            out["stored_coordinator_verdicts"][sysdir.name] = res
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"{len(decoys)} informative decoys, {len(controls)} controls")
    for c in CUMULATIVE + LEAVE_OUT:
        r = out["reference_claim"][c]
        print(f"  {c:18s} FS {r['false_support']:3d}  completed {r['completed']:3d}  " +
              " ".join(f"{f}={n}" for f, n in r["by_family"].items() if n))
    for k, r in out["stored_coordinator_verdicts"].items():
        print(k, r["n_decoy_runs"], r["n_control_runs"], {c: (v["false_support_runs"], v["completed_runs"]) for c, v in r.items() if isinstance(v, dict)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
