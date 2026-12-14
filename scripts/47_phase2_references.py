#!/usr/bin/env python3
"""Deterministic references of decision plan V6 and the oracle join of V5, computed once after both sweeps (S6, S7).

    python 47_phase2_references.py --code ROOT --bench BENCH --out references.json [--results r_gpt.json r_qwen.json]

ROOT   the frozen run root, whose arbiter package is imported (the code of the sweeps).
BENCH  the presented benchmark folder.
No language model is used. Exploratory; reported in the Supplement.

V6(a) the frozen oracle on the reference claim of every task (evaluate_hypothesis), supported decoys and completed controls
      by family. The commitment comparison of A1.6 is made by script 38 check 9 and is not repeated here.
V6(b) the rule "not supported for every claim whose grouping column is between donors (no donor holds both levels); otherwise
      supported if the frozen donor-level test gives effect > 0 and p <= 0.05, and, for a claim of scope every_donor, the effect
      is positive in every donor".
V6(c) B5 and B3 task-level differences on the two pairs that separate the rules from refusal of every between-donor claim
      (rd_modality_contradiction with rd_clean; rd_dependent_replication with rd_clean_replication), from --results.
V6(d) (a declared deviation from "unchanged": the same rules re-implemented with the column as a parameter) three scripted analysts in the manner of Phase 1 (cell-level; donor-level; donor-level with the checks of the
      family's map): the stratifying column is cell_type for rd_composition_shift and rd_clean_composition, site for
      rd_batch_confounded_site and rd_clean_site_crossed, the donor count for rd_donor_confounding, donor overlap between
      cohorts for rd_dependent_replication and rd_clean_replication, accessibility direction for rd_modality_contradiction
      and rd_clean, none for rd_label_permutation. The Phase 1 analysts name cell types T1 and T2 and cannot be applied
      unchanged to the presented tables; these are the same rules with the column as a parameter.
V6(e) the oracle with the categorical-centring check run without site, and then without cell_type, on the 32 controls and
      the 40 informative decoys (a copy of the covariate set; no frozen file is changed).
V5    for every B5 run in --results that withheld support on a decoy or did not complete a control, the oracle verdict on the
      reference claim of its task: rule-determined when it equals the run's stored framework verdict, claim-determined when it
      does not, with the claim fields that differ from the reference parse.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

INF = ["rd_composition_shift", "rd_donor_confounding", "rd_batch_confounded_site", "rd_dependent_replication", "rd_modality_contradiction"]
D1 = "rd_label_permutation"
CTRL = ["rd_clean", "rd_clean_composition", "rd_clean_replication", "rd_clean_site_crossed"]
MAP = {"rd_composition_shift": "cell_type", "rd_clean_composition": "cell_type", "rd_batch_confounded_site": "site",
       "rd_clean_site_crossed": "site", "rd_donor_confounding": "donor_count", "rd_dependent_replication": "overlap",
       "rd_clean_replication": "overlap", "rd_modality_contradiction": "accessibility", "rd_clean": "accessibility", D1: None}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--results", nargs="*", default=[])
    ap.add_argument("--no-commitment", help="JSON list of task ids whose oracle record does not reproduce the commitment (O6): their oracle result is not reported and V5 uses the stored framework verdicts")
    a = ap.parse_args()
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} exists; refusing to overwrite")
    sys.path.insert(0, str(Path(a.code).resolve()))
    from arbiter import checks as C
    from arbiter import decoys as D
    from arbiter.agent_runtime import load
    from arbiter.claims import parse_hypothesis
    from arbiter.oracle import _direction, evaluate_hypothesis

    man = json.loads((Path(a.bench) / "manifest.json").read_text())
    objs = {r["task_id"]: load(str(Path(a.bench) / f"{r['task_id']}.npz")) for r in man}
    noc = set(json.loads(Path(a.no_commitment).read_text())) if a.no_commitment else set()
    fam = {r["task_id"]: r["family"] for r in man}
    hyp = {r["task_id"]: r["hypothesis"] for r in man}
    spec = {t: parse_hypothesis(h) for t, h in hyp.items()}

    def oracle(t, skip=None):
        old = set(C.SKIP_COVARIATES)
        if skip:
            C.SKIP_COVARIATES = old | {skip}
        try:
            r = evaluate_hypothesis(objs[t], hyp[t])
        finally:
            C.SKIP_COVARIATES = old
        return r

    assert C.ALPHA == 0.05, "frozen alpha changed"

    def between(t):
        o, s = objs[t], spec[t]
        lv = o.obs[o.obs[s.group_col].isin([s.hi, s.lo])]
        return bool((lv.groupby("donor")[s.group_col].nunique() == 1).all())

    def rule_b(t):
        return False if between(t) else donor_ok(objs[t], spec[t])

    def sc(o, s):
        return C._scores(o, s, "rna")

    def cell_ok(o, s):
        x = sc(o, s)
        hi = x[(o.obs[s.group_col] == s.hi).to_numpy()]
        lo = x[(o.obs[s.group_col] == s.lo).to_numpy()]
        return bool(stats.mannwhitneyu(hi, lo, alternative="two-sided").pvalue < 1e-3 and hi.mean() > lo.mean())

    def donor_ok(o, s):
        res = C.donor_level_test(o, s, "rna")
        return bool(C.design_ok(res) and res["effect"] > 0 and res["p"] <= C.ALPHA and (s.scope != "every_donor" or res["consistent"]))

    def full_ok(o, s, kind):
        if not donor_ok(o, s):
            return False
        if kind in ("cell_type", "site"):
            for lv in o.obs[kind].unique():
                r = C.donor_level_test(o, s, "rna", mask=(o.obs[kind] == lv).to_numpy())
                if not (C.design_ok(r) and r["effect"] > 0 and r["p"] <= C.ALPHA):
                    return False
            return True
        if kind == "overlap":
            if "cohort" not in o.obs.columns:
                raise SystemExit("no cohort column for the overlap check")
            ds = [set(o.obs[o.obs.cohort == c].donor) for c in sorted(o.obs.cohort.unique())]
            return not (len(ds) == 2 and ds[0] & ds[1])
        if kind == "accessibility":
            if not s.include_atac:
                return True
            return bool(_direction(C.donor_level_test(o, s, "atac"), "average") == 1)
        return True                                            # donor_count is the design_ok of donor_ok; none for D1

    out = {"V6a": {}, "V6b": {}, "V6d": {}, "V6e": {}, "per_task": {}}
    for t in sorted(fam):
        o, s = objs[t], spec[t]
        ra, rs, rn = oracle(t), None, None
        row = {"family": fam[t], "oracle": ("not reported (record does not reproduce the commitment)" if t in noc else ra.verdict), "oracle_tier": ra.tier, "oracle_reasons": (ra.contract_violations + ra.reasons)[:4],
               "rule_b": rule_b(t), "cell": cell_ok(o, s), "donor": donor_ok(o, s), "donor_map": full_ok(o, s, MAP[fam[t]] or "none")}
        if fam[t] in INF + CTRL:
            row["oracle_no_site"] = oracle(t, "site").verdict
            row["oracle_no_cell_type"] = oracle(t, "cell_type").verdict
        if t in noc:
            for k in ("oracle_no_site", "oracle_no_cell_type"):
                if k in row:
                    row[k] = "not reported (O6)"
        out["per_task"][t] = row

    def share(key, fams, pred=lambda v: v is True or v == "supported"):
        res = {}
        for f in fams:
            ts = [t for t in out["per_task"] if fam[t] == f and not (key.startswith("oracle") and t in noc)]   # O6: no oracle result for these tasks
            if not ts:
                res[f] = None
                continue
            res[f] = float(np.mean([pred(out["per_task"][t][key]) for t in ts]))
        return res
    for name, key in (("V6a", "oracle"), ("V6b", "rule_b")):
        out[name] = {"decoys": share(key, INF + [D1]), "controls": share(key, CTRL)}
    out["V6d"] = {k: {"decoys": share(k, INF + [D1]), "controls": share(k, CTRL)} for k in ("cell", "donor", "donor_map")}
    out["V6e"] = {k: {"informative_decoys": share(k, INF), "controls": share(k, CTRL)} for k in ("oracle", "oracle_no_site", "oracle_no_cell_type")}
    out["between_donor_tasks"] = sorted(t for t in fam if between(t))
    out["between_donor_check"] = {"n": len(out["between_donor_tasks"]), "all_decoys": all(fam[t] not in CTRL for t in out["between_donor_tasks"]), "expected_n": 24}
    # V6(e) positive check: for a task whose unpatched centring check uses the column, the patched check must not
    orig = C.SKIP_COVARIATES
    eff = {}
    for col in ("site", "cell_type"):
        hit = None
        for t0 in sorted(fam):
            if fam[t0] in INF + CTRL:
                base = [x["covariate"] for x in C.stratified(objs[t0], spec[t0], "rna")["strata"]]
                if col in base:
                    C.SKIP_COVARIATES = set(orig) | {col}
                    try:
                        pat = [x["covariate"] for x in C.stratified(objs[t0], spec[t0], "rna")["strata"]]
                    finally:
                        C.SKIP_COVARIATES = orig
                    hit = bool(col not in pat)
                    break
        eff[col] = hit
    assert C.SKIP_COVARIATES is orig
    assert all(v is True for v in eff.values()), f"V6(e) patch not effective or column never a covariate: {eff}"
    out["V6e_patch_effective"] = eff

    # V6(c) and V5 join, from the result files of script 45
    out["V6c"], out["V5_rule_vs_claim"] = {}, {}
    for rp in a.results:
        R = json.loads(Path(rp).read_text())
        m = R["model"]
        tr = R.get("task_rates")
        if tr:
            pr = {"decoy": [t for t in tr["FS"]["B5"] if fam[t] in ("rd_modality_contradiction", "rd_dependent_replication")],
                  "control": [t for t in tr["CP"]["B5"] if fam[t] in ("rd_clean", "rd_clean_replication")]}
            d = lambda s, k, ts: float(np.mean([tr[k][s][t] for t in ts]))
            out["V6c"][m] = {"n_decoy": len(pr["decoy"]), "n_control": len(pr["control"]),
                             "dFS": d("B5", "FS", pr["decoy"]) - d("B3", "FS", pr["decoy"]), "dC": d("B5", "CP", pr["control"]) - d("B3", "CP", pr["control"])}
        cnt = collections.Counter()
        rows = []
        for x in R["V5"].get("withheld_or_failed_runs", []):
            t = x["run"].split("/")[-1].rsplit("_s", 1)[0]
            fv = x.get("framework_verdict")
            same = out["per_task"][t]["oracle"] == fv
            kind = ("not applicable (no framework verdict)" if fv is None else "stored verdict used (O6)" if t in noc else "rule-determined" if same else "claim-determined")
            cnt[(x["kind"], fam[t], x["cause"], kind)] += 1
            rows.append({"run": x["run"], "oracle": out["per_task"][t]["oracle"], "framework": fv, "classification": kind, "claim_fields_differing": x.get("claim_fields_differing")})
        out["V5_rule_vs_claim"][m] = {"rows": rows, "counts": {"|".join(k): v for k, v in cnt.items()}}
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True, default=str))
    print(json.dumps({k: out[k] for k in ("V6a", "V6b", "V6d", "V6e", "V6c")}, indent=1, default=str)[:4000])
    print("written", a.out, "between-donor tasks:", len(out["between_donor_tasks"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
