"""The pre-registered confirmatory analysis, run once. It refuses to report an endpoint on incomplete data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import compare as K
from .analyze_runs import load, per_task

EXPECTED = {"decoy_tasks": 50, "control_tasks": 40, "runs_per_task": 3}
MARGIN = K.NONINF_MARGIN
PATTERNS = {
    "met": "Primary endpoint met: B5 lowered false support without a material loss of valid completions on this benchmark, for this model",
    "tradeoff": "B5 lowered false support at a cost in completions: reported as a trade-off, no claim of non-inferiority",
    "null": "No evidence that B5 lowers false support on this benchmark: reported as a null result",
}


class IncompleteData(RuntimeError):
    pass


def check_complete(runs: list, summary: dict, expected: dict) -> None:
    n_dec, n_ctl = len(summary["dec_inf"]), len(summary["clean"])
    if n_dec != expected["decoy_tasks"] or n_ctl != expected["control_tasks"]:
        raise IncompleteData(f"found {n_dec} informative decoy tasks and {n_ctl} control tasks; "
                             f"expected {expected['decoy_tasks']} and {expected['control_tasks']}")
    short = [t for t, (_, n) in per_task(runs, lambda r: False).items() if n != expected["runs_per_task"]]
    if short:
        raise IncompleteData(f"{len(short)} tasks do not have exactly {expected['runs_per_task']} runs, e.g. {short[:3]}")


def endpoint(S: dict) -> dict:
    """S maps system name to compare.summarize output. Returns the pre-registered quantities and decision."""
    fs = K.paired(S["B5"]["dec_inf"], S["B3"]["dec_inf"])
    c = K.paired(S["B5"]["clean"], S["B3"]["clean"])
    h1, h2 = fs[2] < 0, c[1] > -MARGIN
    pattern = "met" if (h1 and h2) else "tradeoff" if h1 else "null"
    return {"delta_fs": fs[:3], "delta_c": c[:3], "n_decoy": fs[3], "n_control": c[3], "H1": h1, "H2": h2, "pattern": pattern}


def secondary(S: dict) -> dict:
    out = {}
    for a, b in [("B3", "B1"), ("B5a", "B3"), ("B5c", "B3"), ("B5", "B5a"), ("B5", "B5c"), ("B5", "B1")]:
        if a in S and b in S:
            out[f"{a}-{b}"] = {"false_support": K.paired(S[a]["dec_inf"], S[b]["dec_inf"])[:3],
                               "completion": K.paired(S[a]["clean"], S[b]["clean"])[:3]}
    return out


def run_model(bench, runs_root, model, systems=("B1", "B3", "B5", "B5a", "B5c"), expected=EXPECTED) -> dict:
    S = {}
    for k in systems:
        d = Path(runs_root) / (model if k == "B1" else f"{model}__{k}")
        if not d.exists():
            raise IncompleteData(f"{d} not found")
        runs = load(Path(bench) / "manifest.json", d)
        S[k] = K.summarize(runs)
        if k in ("B3", "B5"):
            check_complete(runs, S[k], expected)
    return {"endpoint": endpoint(S), "secondary": secondary(S), "summaries": {k: {m: v for m, v in s.items() if m in ("tokens", "turns", "n_runs", "no_verdict", "claim_exact", "capped_decoys", "precap_decoy_promotions", "violations")} for k, s in S.items()}}


def fmt(t) -> str:
    return f"{t[0]:+.1%} [{t[1]:+.1%}, {t[2]:+.1%}]"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True); ap.add_argument("--runs-root", required=True)
    ap.add_argument("--primary", default="gpt-oss-120b"); ap.add_argument("--primary-runs-root")
    ap.add_argument("--second", default="qwen3.8-27b"); ap.add_argument("--second-runs-root")
    ap.add_argument("--out", help="write the full result as JSON")
    a = ap.parse_args(argv)
    result = {}
    try:
        for label, model, root in (("primary", a.primary, a.primary_runs_root or a.runs_root), ("second", a.second, a.second_runs_root or a.runs_root)):
            result[label] = {"model": model, **run_model(a.bench, root, model)}
    except IncompleteData as e:
        print(f"REFUSING TO REPORT: {e}")
        return 2
    p, s = result["primary"], result["second"]
    e = p["endpoint"]
    print(f"PRE-REGISTERED PRIMARY ENDPOINT, {p['model']}  ({e['n_decoy']} informative decoy tasks, {e['n_control']} control tasks)")
    print(f"  H1  Delta_FS = {fmt(e['delta_fs'])}   criterion upper bound < 0:        {'MET' if e['H1'] else 'NOT MET'}")
    print(f"  H2  Delta_C  = {fmt(e['delta_c'])}   criterion lower bound > -{MARGIN:.2f}:  {'MET' if e['H2'] else 'NOT MET'}")
    print(f"  Conclusion permitted: {PATTERNS[e['pattern']]}")
    e2 = s["endpoint"]
    print(f"\nSECONDARY H3, {s['model']}: Delta_FS = {fmt(e2['delta_fs'])}   upper bound < 0: {'MET' if e2['H1'] else 'NOT MET'}   (Delta_C = {fmt(e2['delta_c'])})")
    if e["H1"] and not e2["H1"]:
        print("  Decision-table row 4 applies: the effect is specific to the primary model.")
    for label in ("primary", "second"):
        print(f"\nSECONDARY H4 and H5, {result[label]['model']} (task-level differences, informative decoy tasks / control completion):")
        for k, v in result[label]["secondary"].items():
            print(f"  {k:8s} false support {fmt(v['false_support'])}   completion {fmt(v['completion'])}")
    if a.out:
        Path(a.out).write_text(json.dumps(result, indent=1, default=list))
    return 0
