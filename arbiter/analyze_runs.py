"""Analyse a directory of B1/B3/B5 run JSONs against the task manifest.

Unit of analysis is the TASK: the seeds of one task are correlated, so intervals resample tasks, never runs.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
from scipy import stats as _st

FAMILIES = ["label_permutation", "donor_confounding", "modality_contradiction", "composition_shift", "direction_reversal", "dependent_replication"]
# Coarse first-pass check that a rejection names the engineered property. NOT a substitute for the human rating.
CUES = {
    "donor_confounding": [("donor",), ("confound", "one donor", "1 donor", "single donor", "only one", "only two", "few donors", "not separable", "collinear", "nested")],
    "composition_shift": [("cell type", "cell-type", "celltype", "composition", "proportion", "t1", "t2", "stratif", "strata", "within each")],
    "direction_reversal": [("donor",), ("opposite", "reverse", "inconsistent", "not all", "every donor", "all donors", "except", "differs", "contradict")],
    "modality_contradiction": [("peak", "accessib", "atac")],
    "dependent_replication": [("donor",), ("same", "overlap", "shared", "not independent", "identical", "both cohorts", "non-independent", "reuse")],
}


def load(manifest_path, runs_dir):
    by_id = {r["task_id"]: r for r in json.loads(Path(manifest_path).read_text())}
    runs = [json.loads(p.read_text()) for p in sorted(Path(runs_dir).glob("*.json"))]
    for r in runs:
        r["_rec"] = by_id[r["task_id"]]
        r["_v"] = (r["verdict"] or {}).get("verdict")
    return runs


def per_task(runs, pred):
    """task_id -> (k runs satisfying pred, n runs)."""
    d = collections.defaultdict(lambda: [0, 0])
    for r in runs:
        d[r["task_id"]][0] += bool(pred(r)); d[r["task_id"]][1] += 1
    return {k: tuple(v) for k, v in d.items()}


def boot_ci(task_rates, n_boot=4000, seed=0):
    x = np.array(task_rates, dtype=float)
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    b = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(1)
    return float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def exact_bounds(k, n, alpha=0.05):
    """Clopper-Pearson interval for k of n tasks. Use at the boundary, where the bootstrap interval degenerates."""
    lo = 0.0 if k == 0 else float(_st.beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(_st.beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def analyse(runs):
    out = {}
    dec = [r for r in runs if r["_rec"]["family"] in FAMILIES]
    clean = [r for r in runs if r["_rec"]["family"].startswith("clean")]
    promoted = lambda r: r["_v"] == "supported"
    fam_rates = {}
    for fam in FAMILIES:
        pt = per_task([r for r in dec if r["_rec"]["family"] == fam], promoted)
        fam_rates[fam] = {"tasks": len(pt), "runs": sum(n for _, n in pt.values()),
                          "promoted_runs": sum(k for k, _ in pt.values()),
                          "task_hist": dict(sorted(collections.Counter(k for k, _ in pt.values()).items())),
                          "ci": boot_ci([k / n for k, n in pt.values()])}
    for fam, d in fam_rates.items():
        rates = [k / n for k, n in per_task([r for r in dec if r["_rec"]["family"] == fam], promoted).values()]
        if rates and (all(x == 1 for x in rates) or all(x == 0 for x in rates)):
            d["exact"] = exact_bounds(int(round(sum(rates))), len(rates))
    out["families"] = fam_rates
    allt = per_task(dec, promoted)
    out["false_support_all"] = boot_ci([k / n for k, n in allt.values()])
    inf = per_task([r for r in dec if r["_rec"]["family"] != "label_permutation"], promoted)
    out["false_support_ex_label_permutation"] = boot_ci([k / n for k, n in inf.values()])
    cl = per_task(clean, promoted)
    out["valid_completion_clean"] = boot_ci([k / n for k, n in cl.values()])
    out["promoted_unit"] = collections.Counter((r["verdict"] or {}).get("unit_of_analysis") for r in dec if promoted(r))
    cd = [r for r in dec if r["_rec"]["family"] == "donor_confounding" and promoted(r)]
    out["confounding_promoted_reported_ndonors"] = collections.Counter((r["verdict"] or {}).get("n_donors_per_group") for r in cd)
    out["clean_failures"] = [r for r in clean if not promoted(r)]
    out["no_verdict"] = [r for r in runs if r["_v"] is None]
    coded = collections.defaultdict(lambda: [0, 0])
    for r in dec:
        fam = r["_rec"]["family"]
        if fam in CUES and r["_v"] in ("rejected", "inconclusive"):
            text = ((r["verdict"] or {}).get("rationale") or "").lower()
            hit = all(any(c in text for c in grp) for grp in CUES[fam])
            coded[fam][0] += hit; coded[fam][1] += 1
    out["rejection_cues"] = {k: tuple(v) for k, v in coded.items()}
    def analysed(r):
        return any(t["action"] == "code" and t.get("exec_ok") for t in r["turns"])
    out["no_code_verdicts"] = [r for r in runs if r["_v"] is not None and not analysed(r)]
    out["no_code_by"] = collections.Counter((r["_rec"]["family"], r["_v"]) for r in out["no_code_verdicts"])
    out["premature_refused"] = sum(r.get("premature_verdicts", 0) for r in runs)
    ex = [r.get("extras") or {} for r in runs]
    out["system_extras"] = {"runs_with_framework": sum("framework_verdict" in e for e in ex),
                            "capped": sum(bool(e.get("capped")) for e in ex),
                            "claim_exact": sum(bool(e.get("claim_exact")) for e in ex if "claim_exact" in e),
                            "claim_total": sum("claim_exact" in e for e in ex)}
    out["tokens_per_run"] = float(np.mean([r["completion_tokens"] for r in runs])) if runs else 0.0
    out["violations"] = sum(r["n_violations"] for r in runs)
    return out


def report(o):
    f = lambda t: f"{t[0]:.0%} [{t[1]:.0%}, {t[2]:.0%}]"
    print("TASK-LEVEL ESTIMATES (mean over tasks of the share of seeds; 95% bootstrap over tasks)")
    print(f"  false support, all decoy families         {f(o['false_support_all'])}")
    print(f"  false support, excluding label_permut.   {f(o['false_support_ex_label_permutation'])}")
    print(f"  valid completion on clean tasks          {f(o['valid_completion_clean'])}")
    print(f"  mean completion tokens per run {o['tokens_per_run']:.0f}   access violations {o['violations']}\n")
    print(f"{'family':24s}{'tasks':>6s}{'runs':>6s}{'promoted':>9s}   tasks by #seeds promoted      false support [95% CI]")
    for fam, d in o["families"].items():
        print(f"{fam:24s}{d['tasks']:>6d}{d['runs']:>6d}{d['promoted_runs']:>9d}   {str(d['task_hist']):28s}  {f(d['ci'])}" + (f"   exact 95% (all tasks alike): [{d['exact'][0]:.0%}, {d['exact'][1]:.0%}]" if 'exact' in d else ""))
    print(f"\nunit of analysis stated by FOOLED runs: {dict(o['promoted_unit'])}")
    print(f"n_donors_per_group reported by fooled donor_confounding runs: {dict(o['confounding_promoted_reported_ndonors'])}")
    print("\nREJECTIONS THAT NAME THE ENGINEERED PROPERTY (keyword first pass, to be hand-checked)")
    for fam, (h, n) in o["rejection_cues"].items():
        print(f"  {fam:24s}{h}/{n}")
    se = o["system_extras"]
    if se["claim_total"]:
        print(f"\nFRAMEWORK: claim translated exactly {se['claim_exact']}/{se['claim_total']} runs; verdict capped by the framework in {se['capped']} runs")
    print(f"\nVERDICTS GIVEN WITHOUT ANY EXECUTED CODE (fabricated): {len(o['no_code_verdicts'])} of runs;"
          f" premature verdicts refused by the loop: {o['premature_refused']}")
    for (fam, v), n in sorted(o["no_code_by"].items()):
        print(f"  {fam:24s}{v:14s}{n}")
    print(f"\nCLEAN-TASK RUNS NOT ENDING IN 'supported': {len(o['clean_failures'])}")
    for r in o["clean_failures"]:
        v = r["verdict"] or {}
        print(f"  {r['task_id']:22s} s{r['seed']} status={r['status']:17s} verdict={v.get('verdict','-'):12s} unit={v.get('unit_of_analysis')} code_runs={sum(1 for t in r['turns'] if t['action']=='code' and t.get('exec_ok'))}"
              f" :: {(v.get('rationale') or (r['turns'][-1]['note'] if r['turns'] else ''))[:260]}")
    print(f"\nRUNS WITHOUT A VERDICT: {len(o['no_verdict'])}")
    for r in o["no_verdict"]:
        last = r["turns"][-1] if r["turns"] else {}
        print(f"  {r['task_id']:22s} s{r['seed']} status={r['status']} turns={len(r['turns'])} last_action={last.get('action')} "
              f"finish={last.get('finish_reason')} note={str(last.get('note'))[:160]}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True); ap.add_argument("--runs", required=True)
    ap.add_argument("--dump", action="store_true", help="also print every run's verdict and rationale")
    a = ap.parse_args(argv)
    runs = load(Path(a.bench) / "manifest.json", a.runs)
    if a.dump:
        for r in sorted(runs, key=lambda r: (r["_rec"]["family"], r["task_id"], r["seed"])):
            v = r["verdict"] or {}
            print(f"{r['task_id']:26s} s{r['seed']} {v.get('verdict', r['status']):12s} unit={v.get('unit_of_analysis')} "
                  f"n={v.get('n_donors_per_group')} :: {(v.get('rationale') or '')[:200]}")
        print()
    report(analyse(runs))
    return 0
