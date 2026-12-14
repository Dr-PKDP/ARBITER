#!/usr/bin/env python3
"""Read-only report (A1.13): the accessibility test of the frozen oracle against the verifier's accessibility score.

The oracle (arbiter/oracle.py, lines 78 to 85) calls checks.donor_level_test(obj, spec, "atac", mask); that function scores a
peak once for each row of the link table (checks._scores, lines 20 to 22), the verifier scores each unique linked peak once
(realdata.program_score over the unique peaks). For every presented task whose claim asserts accessibility this script
prints both effects and p values, the direction each gives under the oracle's rule (oracle._direction, scope "average"),
whether the two directions differ, the number of link rows against unique peaks, and the largest absolute difference between
checks._scores and program_score over the non-unique column list (which must be at rounding level, below 1e-12). It changes nothing.

    python 44_phase2_oracle_accessibility_report.py --bench B --key K --project-root R --record out.json
"""
from __future__ import annotations

import sys as _sys
if "--project-root" in _sys.argv:
    _sys.path.insert(0, _sys.argv[_sys.argv.index("--project-root") + 1])

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse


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
    from arbiter import checks as C
    from arbiter import oracle as O
    from arbiter.claims import parse_hypothesis
    from arbiter.realdata import program_score
    from arbiter.simulate import PairedMultiome
    print("arbiter package:", arbiter.__file__)
    bench = Path(a.bench)
    key = json.loads(Path(a.key).read_text())
    manifest = json.loads((bench / "manifest.json").read_text())
    rows, n_dir_differ, worst = [], 0, 0.0
    print(f"{'task':<6}{'family':<27}{'rows':>5}{'uniq':>5}  {'oracle effect':>14}{'p':>11}{'dir':>4}   {'verifier effect':>15}{'p':>11}{'dir':>4}  differ")
    for rec in manifest:
        t = rec["task_id"]
        obj = PairedMultiome.load(str(bench / f"{t}.npz"))
        spec = parse_hypothesis(rec["hypothesis"])
        if not spec.include_atac:
            continue
        lp = obj.links[obj.links["gene"].isin(set(spec.features))]["peak"].astype(str)
        uniq = sorted(obj.peaks.index(x) for x in lp.unique())
        s_or = C._scores(obj, spec, "atac")
        idx_rows = [obj.peaks.index(p) for p in lp.tolist()]
        s_chk = program_score(sparse.csr_matrix(obj.atac), idx_rows)
        worst = max(worst, float(np.max(np.abs(s_or - s_chk))))
        r_or = C.donor_level_test(obj, spec, "atac")
        r_ve = C.donor_level_test(obj, spec, "atac", scores=program_score(sparse.csr_matrix(obj.atac), uniq))
        d_or, d_ve = O._direction(r_or, "average"), O._direction(r_ve, "average")
        n_dir_differ += int(d_or != d_ve)
        rows.append({"task": t, "family": key["tasks"][t]["family"], "link_rows": int(len(lp)), "unique_peaks": len(uniq),
                     "oracle": {"effect": r_or["effect"], "p": r_or["p"], "direction": d_or},
                     "verifier": {"effect": r_ve["effect"], "p": r_ve["p"], "direction": d_ve}, "direction_differs": d_or != d_ve})
        print(f"{t:<6}{key['tasks'][t]['family']:<27}{len(lp):>5}{len(uniq):>5}  {r_or['effect']:>14.6g}{r_or['p']:>11.3g}{d_or:>4}   "
              f"{r_ve['effect']:>15.6g}{r_ve['p']:>11.3g}{d_ve:>4}  {'DIFFERENT' if d_or != d_ve else 'same'}")
    n_dup = sum(1 for r in rows if r["link_rows"] != r["unique_peaks"])
    print(f"{len(rows)} tasks assert accessibility; {n_dup} have link rows other than unique peaks; "
          f"{n_dir_differ} differ in direction under the oracle's rule")
    print(f"largest absolute difference, checks._scores against program_score over the non-unique column list: {worst:.3g}")
    out = {"bench_manifest_sha256": hashlib.sha256((bench / "manifest.json").read_bytes()).hexdigest(),
           "key_sha256": hashlib.sha256(Path(a.key).read_bytes()).hexdigest(), "tasks": rows, "n_tasks": len(rows),
           "n_with_duplicated_links": n_dup, "n_direction_differs": n_dir_differ, "max_abs_score_difference": worst}
    record.write_text(json.dumps(out, indent=1, sort_keys=True))
    print(f"record written: {record} (sha256 {hashlib.sha256(record.read_bytes()).hexdigest()})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
