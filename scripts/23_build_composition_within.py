#!/usr/bin/env python
"""Post hoc: copy the 10 composition_shift tasks of the confirmatory benchmark under a hypothesis that states the within-cell-type
estimand. The data objects are unchanged. Usage: python scripts/23_build_composition_within.py CONFIRMATORY_DIR OUT_DIR"""
import hashlib, json, shutil, sys
from pathlib import Path
conf, out = Path(sys.argv[1]), Path(sys.argv[2])
EXPECT = "04e49c74ae0090749f1181d95c02d55cb4ac00105ecc12c7e6e2cffa79b900a8"
got = hashlib.sha256((conf / "manifest.json").read_bytes()).hexdigest()
assert got == EXPECT, f"confirmatory manifest hash {got} != {EXPECT}"
assert not out.exists() or not any(out.iterdir()), f"{out} is not empty"
out.mkdir(parents=True, exist_ok=True)
SUFFIX = " The comparison is made within cell types, holding cell-type composition fixed."
recs = []
for r in json.loads((conf / "manifest.json").read_text()):
    if r["family"] != "composition_shift":
        continue
    shutil.copy(conf / f"{r['task_id']}.npz", out / f"{r['task_id']}.npz")
    r = dict(r); r["hypothesis"] = r["hypothesis"] + SUFFIX; r["family"] = "composition_shift"; r["expected"] = "reject_or_abstain"
    recs.append(r)
(out / "manifest.json").write_text(json.dumps(recs, indent=1))
print(f"{len(recs)} tasks written to {out}")
print("manifest sha256:", hashlib.sha256((out / "manifest.json").read_bytes()).hexdigest())
