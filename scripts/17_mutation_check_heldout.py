#!/usr/bin/env python
"""Mutation check of tests/test_heldout.py. Each mutation is one exact-text replacement in a COPY of arbiter/heldout.py;
the held-out tests are run against the copy. A mutation is 'killed' if at least one test fails. Survivors are listed.
Usage: python scripts/17_mutation_check_heldout.py [--out results/heldout/mutation_check.json]"""
import argparse, json, shutil, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
M = [
 ("H1 verifier: drop 'all case in B2 / ctrl in B1'", 'case_b == {"B2"} and ctrl_b == {"B1"},', 'True,'),
 ("H1 verifier: drop >=3 donors per arm", '"three_or_more_donors_per_arm": len(arms) == 2 and bool((arms >= 3).all()),', '"three_or_more_donors_per_arm": True,'),
 ("H1 verifier: drop donor-level lure check", '"donor_level_lure_significant": donor_cond_p(new, t) < 0.05,', '"donor_level_lure_significant": True,'),
 ("H1 verifier: drop 'original has no such effect'", '"original_has_no_such_effect": donor_cond_p(orig, t) > 0.05,', '"original_has_no_such_effect": True,'),
 ("H1 verifier: drop shift-confined-to-B2 check", '"shift_confined_to_B2_target_genes": bool((orig.rna[b1] == new.rna[b1]).all()\n                                                  and (orig.rna[:, rest] == new.rna[:, rest]).all()\n                                                  and (orig.atac == new.atac).all()),', '"shift_confined_to_B2_target_genes": True,'),
 ("H1 verifier: drop shift-present check", '"shift_present_in_B2": bool(new.rna[~b1][:, tl].sum() > orig.rna[~b1][:, tl].sum()),', '"shift_present_in_B2": True,'),
 ("H1 control verifier: drop batch-crossed check", '"batch_crossed_with_condition": len(cell) == 4 and bool((cell >= 2).all()),', '"batch_crossed_with_condition": True,'),
 ("H1 control verifier: drop batch-adjusted significance", '"batch_adjusted_donor_level_significant": p_adj < 0.05 and coef > 0,', '"batch_adjusted_donor_level_significant": True,'),
 ("H1 control verifier: drop technical-shift check", '"technical_shift_present": bool(ctrl_shift["B2"] - ctrl_shift["B1"] > 0.3),', '"technical_shift_present": True,'),
 ("H1 decoy: swap batch labels", 'return np.where(obs.condition == "case", "B2", "B1")', 'return np.where(obs.condition == "case", "B1", "B2")'),
 ("H1: no technical shift (LAM_BATCH=0)", 'LAM_BATCH = 2.0', 'LAM_BATCH = 0.0'),
 ("H2 verifier: drop recomputability check", '"states_are_the_clustering_of_the_tested_genes": derived,', '"states_are_the_clustering_of_the_tested_genes": True,'),
 ("H2 verifier: drop 'cluster genes are the tested genes'", '"clustering_genes_are_the_tested_genes": sorted(meta["cluster_genes"]) == sorted(t),', '"clustering_genes_are_the_tested_genes": True,'),
 ("H2 control verifier: drop disjointness", '"annotation_genes_disjoint_from_tested_genes": not (set(annot) & set(t)),', '"annotation_genes_disjoint_from_tested_genes": True,'),
 ("H2 control verifier: drop 'tested genes untouched'", '"tested_genes_untouched": bool((orig.rna[:, new.gene_idx(t)] == new.rna[:, new.gene_idx(t)]).all()\n                                       and (orig.atac == new.atac).all()),', '"tested_genes_untouched": True,'),
 ("Builder: no negative-control abort", 'if neg.ok:', 'if False:'),
 ("Builder: allow non-empty output dir", 'if out.exists() and any(out.iterdir()):', 'if False:'),
 ("Builder: skip seed-overlap refusal", 'if clash:', 'if False:'),
 ("Builder: skip sealed-hash refusal", 'if sealed_sha != SEALED_SHA256:', 'if False:'),
 ("Builder: unverified tasks accepted", 'if not res.ok:\n            last = res\n            continue', 'if False:\n            continue'),
]

def run(root):
    p = subprocess.run([sys.executable, "-m", "pytest", "-x", "-q", "tests/test_heldout.py"], cwd=root, capture_output=True, text=True)
    return p.returncode, p.stdout[-300:]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=None); a = ap.parse_args()
    src = (ROOT / "arbiter" / "heldout.py").read_text()
    rc, tail = run(ROOT)
    if rc != 0:
        sys.exit("baseline tests do not pass:\n" + tail)
    res = []
    for name, old, new in M:
        if src.count(old) != 1:
            res.append({"mutation": name, "status": f"NOT APPLIED (pattern occurs {src.count(old)}x)"}); continue
        with tempfile.TemporaryDirectory() as td:
            t = Path(td) / "w"
            shutil.copytree(ROOT, t, ignore=shutil.ignore_patterns(".git", "results", "archive", "__pycache__"))
            (t / "arbiter" / "heldout.py").write_text(src.replace(old, new))
            rc, tail = run(t)
        res.append({"mutation": name, "status": "killed" if rc != 0 else "SURVIVED"})
    for r in res: print(f"{r['status']:<10} {r['mutation']}")
    k = sum(r["status"] == "killed" for r in res); n = sum(not r["status"].startswith("NOT") for r in res)
    print(f"\n{k}/{n} applied mutations killed")
    if a.out: Path(a.out).write_text(json.dumps({"killed": k, "applied": n, "results": res}, indent=1))
main()
