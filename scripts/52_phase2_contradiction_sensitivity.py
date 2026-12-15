#!/usr/bin/env python3
"""Read-only report: sensitivity of the every-donor contradiction to its significance and effect-size thresholds.

For every presented task whose claim has scope every_donor, the script takes the within-donor contrast of each donor
whose effect is negative, computes the one-sided Mann-Whitney p value over that donor's cells that checks.opposing_donors
uses, and reports for a grid of p thresholds and effect-size floors whether the task would hold an eligible
contradiction. The frozen setting is p <= 0.05 with no effect-size floor. The script changes nothing.

    python 52_phase2_contradiction_sensitivity.py --bench B --key K --project-root R --record out.json
"""
from __future__ import annotations

import sys as _sys
if "--project-root" in _sys.argv:
    _sys.path.insert(0, _sys.argv[_sys.argv.index("--project-root") + 1])

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

P_GRID = (0.05, 0.01, 0.001, 0.0001)
EFFECT_FLOORS = (0.0, 0.02, 0.05)      # in log1p score units, applied to the donor's own contrast


def donor_contrasts(obj, spec):
    """One row per donor with a negative within-donor effect: effect, cell counts and the one-sided p of the check."""
    from arbiter import checks as C
    res = C.donor_level_test(obj, spec, "rna", None)
    s = C._scores(obj, spec, "rna")
    donor = obj.obs.donor.to_numpy()
    grp = obj.obs[spec.group_col].to_numpy()
    rows = []
    for d, eff in res["per_donor"].items():
        if eff >= 0:
            continue
        m = donor == d
        a, b = s[m & (grp == spec.hi)], s[m & (grp == spec.lo)]
        p = float(stats.mannwhitneyu(a, b, alternative="less").pvalue) if len(a) > 1 and len(b) > 1 else 1.0
        rows.append({"donor": str(d), "effect": float(eff), "n_hi": int(len(a)), "n_lo": int(len(b)), "p": p})
    return rows, res


def contradicted(rows: list[dict], p_max: float, floor: float) -> bool:
    return any(r["p"] <= p_max and r["effect"] <= -floor for r in rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--project-root", required=True)
    ap.add_argument("--record", required=True)
    a = ap.parse_args()
    record = Path(a.record)
    if record.exists():
        raise SystemExit(f"{record} exists; refusing to overwrite")
    import arbiter
    from arbiter.claims import parse_hypothesis
    from arbiter.simulate import PairedMultiome
    print("arbiter package:", arbiter.__file__)
    bench = Path(a.bench)
    key = json.loads(Path(a.key).read_text())
    manifest = json.loads((bench / "manifest.json").read_text())
    tasks, by_family = [], defaultdict(lambda: defaultdict(int))
    n_by_family = defaultdict(int)
    for rec in manifest:
        t = rec["task_id"]
        spec = parse_hypothesis(rec["hypothesis"])
        if spec.scope != "every_donor":
            continue
        obj = PairedMultiome.load(str(bench / f"{t}.npz"))
        rows, res = donor_contrasts(obj, spec)
        fam = key["tasks"][t]["family"]
        n_by_family[fam] += 1
        grid = {f"p<={p},floor={f}": contradicted(rows, p, f) for p in P_GRID for f in EFFECT_FLOORS}
        for k, v in grid.items():
            by_family[fam][k] += int(v)
        tasks.append({"task": t, "family": fam, "n_donors": res["n_donors"], "n_negative_donors": len(rows),
                      "most_negative_effect": min((r["effect"] for r in rows), default=None),
                      "smallest_p": min((r["p"] for r in rows), default=None),
                      "donor_rows": rows, "contradicted": grid})
        frozen = grid["p<=0.05,floor=0.0"]
        print(f"{t:<6}{fam:<24} donors {res['n_donors']:>2} negative {len(rows):>2} "
              f"smallest p {min((r['p'] for r in rows), default=float('nan')):>10.3g} "
              f"frozen setting contradicted {frozen}  any setting differs {len(set(grid.values())) > 1}")
    print()
    for fam, d in sorted(by_family.items()):
        print(f"{fam}: {n_by_family[fam]} tasks")
        for k, v in sorted(d.items()):
            print(f"   {k:<26} contradicted in {v} of {n_by_family[fam]}")
    out = {"bench_manifest_sha256": hashlib.sha256((bench / "manifest.json").read_bytes()).hexdigest(),
           "key_sha256": hashlib.sha256(Path(a.key).read_bytes()).hexdigest(),
           "p_grid": P_GRID, "effect_floors": EFFECT_FLOORS, "tasks": tasks,
           "by_family": {f: dict(d) for f, d in by_family.items()}, "tasks_per_family": dict(n_by_family)}
    record.write_text(json.dumps(out, indent=1, sort_keys=True))
    print(f"record written: {record} (sha256 {hashlib.sha256(record.read_bytes()).hexdigest()})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
