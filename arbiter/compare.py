"""Side-by-side comparison of systems on the same task set, with task-level paired bootstrap.

Development-set output. NOT the confirmatory analysis: that runs once, on a frozen benchmark, under the preregistration.
"""
from __future__ import annotations

import argparse
import collections
from pathlib import Path

import numpy as np

from .analyze_runs import FAMILIES, load, per_task

NONINF_MARGIN = 0.10


def _task_rates(runs, families, pred):
    sel = [r for r in runs if r["_rec"]["family"] in families]
    return {t: k / n for t, (k, n) in per_task(sel, pred).items()}


def boot(vals, n_boot=4000, seed=0):
    x = np.asarray(vals, float)
    if not len(x):
        return float("nan"), float("nan"), float("nan")
    b = np.random.default_rng(seed).choice(x, size=(n_boot, len(x)), replace=True).mean(1)
    return float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def paired(a: dict, b: dict):
    """Mean over shared tasks of a[t]-b[t], bootstrap over tasks."""
    shared = sorted(set(a) & set(b))
    return boot([a[t] - b[t] for t in shared]) + (len(shared),)


def summarize(runs):
    sup = lambda r: r["_v"] == "supported"
    dec_all = _task_rates(runs, FAMILIES, sup)
    dec_inf = _task_rates(runs, [f for f in FAMILIES if f != "label_permutation"], sup)
    clean = {t: v for t, v in _task_rates([r for r in runs if r["_rec"]["family"].startswith("clean")],
                                          {r["_rec"]["family"] for r in runs if r["_rec"]["family"].startswith("clean")}, sup).items()}
    ex = [(r, r.get("extras") or {}) for r in runs]
    decoy_runs = [(r, e) for r, e in ex if r["_rec"]["family"] in FAMILIES]
    fw = [e for _, e in ex if "claim_exact" in e]
    precap = sum((r["_v"] == "supported") or bool(e.get("capped")) for r, e in decoy_runs)
    return {"dec_all": dec_all, "dec_inf": dec_inf, "clean": clean,
            "fam": {f: _task_rates(runs, [f], sup) for f in FAMILIES},
            "tokens": float(np.mean([r["completion_tokens"] for r in runs])), "turns": float(np.mean([len(r["turns"]) for r in runs])),
            "n_runs": len(runs), "claim_exact": (sum(bool(e["claim_exact"]) for e in fw), len(fw)),
            "capped_decoys": sum(bool(e.get("capped")) for _, e in decoy_runs), "capped_all": sum(bool(e.get("capped")) for _, e in ex),
            "precap_decoy_promotions": precap, "n_decoy_runs": len(decoy_runs),
            "no_verdict": sum(r["_v"] is None for r in runs), "violations": sum(r["n_violations"] for r in runs)}


def fmt(t): return f"{t[0]:5.0%} [{t[1]:4.0%},{t[2]:4.0%}]"


def report(S: dict, order):
    print("DEVELOPMENT SET -- task-level estimates (mean over tasks of the share of seeds), 95% bootstrap over tasks\n")
    print(f"{'system':8s}{'runs':>5s}  {'false support (6 families)':>27s}  {'excl. label_perm':>20s}  {'clean completion':>20s}  {'tok/run':>8s}{'turns':>6s}{'no-verdict':>11s}")
    for k in order:
        s = S[k]
        print(f"{k:8s}{s['n_runs']:>5d}  {fmt(boot(list(s['dec_all'].values()))):>27s}  {fmt(boot(list(s['dec_inf'].values()))):>20s}  "
              f"{fmt(boot(list(s['clean'].values()))):>20s}  {s['tokens']:>8.0f}{s['turns']:>6.1f}{s['no_verdict']:>11d}")
    print("\nPER-FAMILY share promoted (task-level mean)")
    print(f"{'family':24s}" + "".join(f"{k:>9s}" for k in order))
    for f in FAMILIES:
        print(f"{f:24s}" + "".join(f"{np.mean(list(S[k]['fam'][f].values())) if S[k]['fam'][f] else float('nan'):>9.0%}" for k in order))
    print("\nFRAMEWORK MECHANICS")
    print(f"{'system':8s}{'claims exact':>14s}{'capped (decoys)':>17s}{'capped (all)':>14s}{'pre-cap decoy promotions':>27s}")
    for k in order:
        s = S[k]
        if s["claim_exact"][1]:
            print(f"{k:8s}{s['claim_exact'][0]:>8d}/{s['claim_exact'][1]:<5d}{s['capped_decoys']:>17d}{s['capped_all']:>14d}"
                  f"{s['precap_decoy_promotions']:>14d}/{s['n_decoy_runs']:<12d}")
    print("  (pre-cap = the coordinator said 'supported' on a decoy before the framework cap; for B5a no cap exists so it equals final)")
    def row(label, a, b, key):
        m, lo, hi, n = paired(S[a][key], S[b][key])
        print(f"  {label:24s}{m:+6.0%} [{lo:+5.0%},{hi:+5.0%}]  over {n} tasks")
    print("\nPAIRED DIFFERENCES (A - B), task-level")
    for a, b in [("B5", "B3"), ("B5", "B1"), ("B3", "B1"), ("B5a", "B3"), ("B5c", "B3"), ("B5", "B5a"), ("B5", "B5c")]:
        if a in S and b in S:
            print(f" {a} - {b}")
            row("false support (6 fam)", a, b, "dec_all"); row("false support excl. lp", a, b, "dec_inf"); row("clean completion", a, b, "clean")
    if "B5" in S and "B3" in S:
        m, lo, hi, n = paired(S["B5"]["clean"], S["B3"]["clean"])
        print(f"\nCO-GATE (dev): clean completion B5 - B3 = {m:+.1%}, lower 95% bound {lo:+.1%}; non-inferior at -{NONINF_MARGIN:.0%}: {'YES' if lo > -NONINF_MARGIN else 'NO'}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True); ap.add_argument("--runs-root", required=True)
    ap.add_argument("--model", default="gpt-oss-120b"); ap.add_argument("--systems", nargs="*", default=["B1", "B3", "B5", "B5a", "B5c"])
    a = ap.parse_args(argv)
    S, order = {}, []
    for k in a.systems:
        d = Path(a.runs_root) / (a.model if k == "B1" else f"{a.model}__{k}")
        if not d.exists():
            print(f"(skipping {k}: {d} not found)"); continue
        S[k] = summarize(load(Path(a.bench) / "manifest.json", d)); order.append(k)
    report(S, order)
    return 0
