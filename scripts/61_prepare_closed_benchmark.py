#!/usr/bin/env python3
"""Split a benchmark into what agents may open and what only the scoring process may read.

    python 61_prepare_closed_benchmark.py --bench BENCH --tasks-out TASKS --key-out KEY [--order-seed 61]

BENCH holds manifest.json (family, expected verdict, target genes of every task) and one task file per task.
TASKS receives the task files only, under neutral names T000, T001, ... (kept as they are when BENCH already uses them), with the
fields `gene_sets` and `meta` of every task emptied, so that neither the file name, the file path nor the file content states
the family or how the object was generated. KEY receives manifest.json with the same neutral identifiers, `source_task_id`
(the identifier in BENCH) and id_map.json. The object digest of every task is checked to be unchanged by the split.

TASKS and KEY must be new, empty and separate, and neither may lie inside BENCH or the other. Run the agents with
`05_run_b1.py --closed --bench KEY --tasks-dir TASKS`; agent code then cannot open KEY, TASKS beyond its own task file, or BENCH.
No language model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arbiter.simulate import PairedMultiome            # noqa: E402

NEUTRAL = re.compile(r"^T\d{3}$")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True); ap.add_argument("--tasks-out", required=True); ap.add_argument("--key-out", required=True)
    ap.add_argument("--order-seed", type=int, default=61)
    a = ap.parse_args(argv)
    bench, tasks, key = Path(a.bench).resolve(), Path(a.tasks_out).resolve(), Path(a.key_out).resolve()
    for name, p in (("--tasks-out", tasks), ("--key-out", key)):
        if p.exists() and any(p.iterdir()):
            raise SystemExit(f"{name} {p} exists and is not empty; refusing to overwrite")
    for x, y in ((tasks, key), (tasks, bench), (key, bench)):
        if x == y or x in y.parents or y in x.parents:
            raise SystemExit(f"{x} and {y} must be separate folders, neither inside the other")
    rows = json.loads((bench / "manifest.json").read_text())
    ids = [r["task_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit("duplicate task identifiers in the manifest")
    keep = all(NEUTRAL.match(i) for i in ids)
    order = np.random.default_rng(a.order_seed).permutation(len(rows))
    new = {rows[int(j)]["task_id"]: f"T{k:03d}" for k, j in enumerate(order)} if not keep else {i: i for i in ids}
    tasks.mkdir(parents=True, exist_ok=True); key.mkdir(parents=True, exist_ok=True)

    out, changed = [], 0
    for r in rows:
        src = bench / f"{r['task_id']}.npz"
        obj = PairedMultiome.load(src)
        dst = tasks / f"{new[r['task_id']]}.npz"
        if keep and not obj.gene_sets and not obj.meta:
            shutil.copyfile(src, dst)                       # already presented: bytes unchanged
        else:
            obj.gene_sets, obj.meta = {}, {}
            obj.save(dst); changed += 1
        again = PairedMultiome.load(dst)
        if again.gene_sets or again.meta:
            raise SystemExit(f"{dst.name}: gene_sets or meta not empty after the split")
        if again.digest() != r["object_digest"]:
            raise SystemExit(f"{r['task_id']}: object digest changed by the split; nothing is released")
        out.append({**r, "task_id": new[r["task_id"]], "source_task_id": r["task_id"]})
    out.sort(key=lambda x: x["task_id"])
    (key / "manifest.json").write_text(json.dumps(out, indent=1, default=str))
    (key / "id_map.json").write_text(json.dumps(new, indent=1, sort_keys=True))
    (key / "tasks_sha256.json").write_text(json.dumps({p.name: sha256_file(p) for p in sorted(tasks.glob("*.npz"))}, indent=1))
    extra = [p.name for p in tasks.iterdir() if not NEUTRAL.match(p.stem) or p.suffix != ".npz"]
    if extra:
        raise SystemExit(f"unexpected files in the task folder: {extra}")
    print(f"{len(out)} tasks; {changed} rewritten with empty gene_sets and meta, {len(out) - changed} copied unchanged; "
          f"neutral identifiers {'kept' if keep else 'assigned by seeded permutation'}")
    print(f"tasks   {tasks}\nkey     {key}  manifest sha256 {sha256_file(key / 'manifest.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
