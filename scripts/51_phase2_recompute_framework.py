#!/usr/bin/env python3
"""Recompute the framework verdict stored in every B5 and B5c run from the claim that run stated, and compare (decision plan O6).

    python 51_phase2_recompute_framework.py --code ROOT --bench BENCH --model-out MODEL=DIR [--model-out MODEL=DIR ...] --out recompute.json

ROOT   the frozen run root, whose arbiter package is imported (the code of the sweeps).
BENCH  the presented benchmark folder (manifest.json and T###.npz).
DIR    a model's output folder holding runs/<model>__B5 and runs/<model>__B5c.

For each run the coordinator-plan turns are read in order and the claim is selected as in arbiter/systems.py: the first plan whose
structured claim parses and passes validate_claim; if none does, no claim was produced and the frozen code stores "inconclusive".
The frozen evaluate() is then applied to the task and the result compared with the stored framework_verdict, tier, required_tier,
independent_units and naive_tier. The claim-fidelity fields are recomputed and compared with the stored claim_fields and claim_exact.
Prints counts and run file names of disagreements only; no verdict value, rate or task family is printed. No language model is used.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--model-out", action="append", required=True, metavar="MODEL=DIR")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} exists; refusing to overwrite")
    sys.path.insert(0, str(Path(a.code).resolve()))
    from arbiter.agent_runtime import load
    from arbiter.oracle import OracleResult, evaluate
    from arbiter.systems import _spec, claim_fidelity, parse_plan, validate_claim

    bench = Path(a.bench)
    hyp = {r["task_id"]: r["hypothesis"] for r in json.loads((bench / "manifest.json").read_text())}
    cache: dict = {}
    rows, bad = [], []
    for spec in a.model_out:
        model, d = spec.split("=", 1)
        for system in ("B5", "B5c"):
            for f in sorted((Path(d) / "runs" / f"{model}__{system}").glob("T*_s[123].json")):
                rec = json.loads(f.read_text())
                ex = rec.get("extras", {})
                if "framework_verdict" not in ex and "claim_missing" not in ex and "claim_fields" not in ex and "claim_exact" not in ex:
                    # a run that ended before the framework step stores no framework fields; nothing to recompute
                    rows.append({"model": model, "system": system, "file": f.name, "status": "no_framework_fields"})
                    continue
                t = rec["task_id"]
                if t not in cache:
                    cache.clear()
                    cache[t] = load(str(bench / f"{t}.npz"))
                obj = cache[t]
                claim = None
                for turn in (x for x in rec["turns"] if x.get("action") == "coordinator_plan"):
                    subs, c, err = parse_plan(turn["content"], True)
                    problems = [err] if err else []
                    if c is not None:
                        problems = validate_claim(obj, c)
                    if not problems and subs:
                        claim = c
                        break
                    claim = None
                fw = (evaluate(obj, _spec(claim)) if claim is not None else
                      OracleResult("inconclusive", 0, 0, 2, ["no valid structured claim was produced, so the claim could not be audited"], [], 0))
                got = {"framework_verdict": fw.verdict, "tier": fw.tier, "required_tier": fw.required_tier,
                       "independent_units": fw.n_independent_units, "naive_tier": fw.naive_tier}
                fid = claim_fidelity(claim, hyp[t])
                diff = {k: [ex.get(k), v] for k, v in got.items() if k in ex and ex.get(k) != v}
                if "framework_verdict" not in ex:
                    diff["framework_verdict"] = [None, fw.verdict] if claim is not None else None
                    diff = {k: v for k, v in diff.items() if v is not None}
                for k in ("claim_exact", "claim_fields"):
                    if k in fid and k in ex and ex[k] != fid[k]:
                        diff[k] = [ex[k], fid[k]]
                row = {"model": model, "system": system, "file": f.name, "status": "agree" if not diff else "differ"}
                if diff:
                    row["differences"] = diff
                    bad.append(f"{model}__{system}/{f.name}")
                rows.append(row)
    n = {}
    for r in rows:
        k = (r["model"], r["system"], r["status"])
        n[k] = n.get(k, 0) + 1
    out = {"rows": rows, "counts": {f"{m}|{s}|{st}": v for (m, s, st), v in sorted(n.items())}, "differing_runs": bad}
    Path(a.out).write_text(json.dumps(out, indent=1))
    for k, v in sorted(out["counts"].items()):
        print(f"  {k}: {v}")
    print(f"{len(rows)} runs; {len(bad)} differ" + (": " + ", ".join(bad[:40]) if bad else ""))
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
