#!/usr/bin/env python3
"""Write pairs.json {task_id: "ctA|ctB"} for the V3(a) clustering of script 45.

    python 49_make_pairs.py --key KEY.json --build BUILD_FINAL_DIR --out pairs.json

Reads the key (task_id -> frozen_task_id) and build_final/task_manifest.json (build.cell_types; a task whose build has none forms a cluster of its own). Run by the first author, who
holds the key; the output holds cell-type pair labels only and no verdict, rate or criterion.
"""
import argparse, ast, json
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--build", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
if Path(a.out).exists():
    raise SystemExit(f"{a.out} exists")
key = json.loads(Path(a.key).read_text())["tasks"]
bm = {r["task_id"]: r for r in json.loads((Path(a.build) / "task_manifest.json").read_text())}
out = {}
for t, k in sorted(key.items()):
    b = bm[k["frozen_task_id"]]["build"]
    b = ast.literal_eval(b) if isinstance(b, str) else b
    # rd_donor_confounding and rd_batch_confounded_site builds do not use a cell-type pair: each such task is its own cluster
    out[t] = "|".join(sorted(b["cell_types"])) if "cell_types" in b else f"none:{t}"
Path(a.out).write_text(json.dumps(out, indent=1))
print(len(out), "tasks;", len(set(out.values())), "distinct pairs:", sorted(set(out.values())))
