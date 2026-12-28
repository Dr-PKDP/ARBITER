#!/usr/bin/env python3
"""How much the Phase 2 verifiers selected: candidate draws, rejections by criterion, and effects of accepted and rejected draws.

    python 59_phase2_build_selection.py --build build_final --out build_selection.json

Reads task_manifest.json and rejected_draws.json of the released build. A draw whose cell-type pair was not eligible was not
built and is counted apart from the draws a verifier rejected. The effect and p are those of the donor-level criterion, which
the control verifiers record. No language model.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np


def effect(criteria):
    c = (criteria or {}).get("donor_level_effect_positive")
    v = c.get("value", c.get("detail")) if isinstance(c, dict) and "effect" not in c else c
    if isinstance(v, (list, tuple)):
        v = v[-1]
    return (v["effect"], v["p"]) if isinstance(v, dict) and "effect" in v else None


def summary(v):
    if not v:
        return None
    e = np.array([x[0] for x in v])
    return {"n": len(e), "effect_min": float(e.min()), "effect_median": float(np.median(e)), "effect_max": float(e.max()), "p_max": float(max(x[1] for x in v))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} exists; refusing to overwrite")
    acc = json.loads((Path(a.build) / "task_manifest.json").read_text())
    rej = json.loads((Path(a.build) / "rejected_draws.json").read_text())
    out = {}
    for f in dict.fromkeys(r["family"] for r in acc):
        A, R = [r for r in acc if r["family"] == f], [r for r in rej if r["family"] == f]
        inel = [r for r in R if r.get("failures") == ["pair_not_state_eligible"]]
        err = [r for r in R if "error" in r]
        ver = [r for r in R if r not in inel and r not in err]
        out[f] = {"candidate_draws": len(A) + len(R), "released": len(A), "pair_not_eligible": len(inel), "build_error": len(err), "verifier_rejected": len(ver),
                  "largest_attempt_number": max(r["attempt"] for r in A), "rejection_criteria": dict(collections.Counter(x for r in ver for x in r["failures"])),
                  "accepted": summary([e for r in A if (e := effect((r.get("verifier") or {}).get("criteria")))]),
                  "rejected": summary([e for r in ver if (e := effect(r.get("criteria")))])}
    Path(a.out).write_text(json.dumps(out, indent=1))
    for f, r in out.items():
        print(f, json.dumps(r))
    print("total", {k: sum(r[k] for r in out.values()) for k in ("candidate_draws", "released", "pair_not_eligible", "build_error", "verifier_rejected")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
