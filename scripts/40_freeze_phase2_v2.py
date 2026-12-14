#!/usr/bin/env python3
"""Second Phase 2 freeze (Amendment 1, A1.10): seal the presented benchmark before any check.

Records the SHA-256 of the amended pre-specification, the presentation and check scripts,
the key, every file of the presented benchmark, every file of the run root's code copy, the
templates and parameters, and names its parents (phase2_freeze.json and the Phase 1 freeze
manifest). Never overwrites. With --verify the recorded hashes are compared with the disk.

    python 40_freeze_phase2_v2.py --run-root /srv/arbiter_root/arbiter_p2run \
        --key /srv/arbiter_root/arbiter_confirmatory/phase2_key.json \
        --p1-freeze <confirmatory freeze manifest .json> --out phase2_freeze_v2.json
    python 40_freeze_phase2_v2.py --verify --out phase2_freeze_v2.json
    python 40_freeze_phase2_v2.py --compare OTHER.json --out phase2_freeze_v2.json     (what differs between two freezes)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

DOCS = ["prespec_realdata_v1_amendment1.md", "37_make_phase2_manifest.py", "38_phase2_g1_checks.py",
        "39_phase2_stub_checks.py", "40_freeze_phase2_v2.py", "41_phase2_smoke_seal.py", "36_run_phase2.sh",
        "35_freeze_phase2.py", "42_phase2_exposure_scan.py", "phase2_freeze.json"]
SUBDIRS = ("arbiter", "scripts", "configs", "bench_p2")
PARENT_P2 = "3880d76cefbec0ce8b645d832b4d7bdb3c694715115a80490c9ecc90b8c9c238"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def tree(root: Path, sub: str) -> dict:
    base = root / sub
    return {str(p.relative_to(root)): sha(p) for p in sorted(base.rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root")
    ap.add_argument("--key")
    ap.add_argument("--p1-freeze")
    ap.add_argument("--out", default="phase2_freeze_v2.json")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--compare", help="a second freeze record; lists the files that differ from --out")
    a = ap.parse_args()
    here = Path.cwd()

    if a.compare:
        x, y = json.loads(Path(a.out).read_text())["files"], json.loads(Path(a.compare).read_text())["files"]
        only_x, only_y = sorted(set(x) - set(y)), sorted(set(y) - set(x))
        diff = sorted(p for p in set(x) & set(y) if x[p] != y[p])
        print(f"{a.out}: {len(x)} files; {a.compare}: {len(y)} files; {len(diff)} differ, {len(only_x)} only in the first, {len(only_y)} only in the second")
        for p in diff:
            print("DIFFERS", p)
        for p in only_x:
            print("ONLY IN FIRST", p)
        for p in only_y:
            print("ONLY IN SECOND", p)
        return 0

    if a.verify:
        rec = json.loads(Path(a.out).read_text())
        bad = [p for p, d in rec["files"].items() if not Path(p).exists() or sha(Path(p)) != d]
        bad += [] if sha(here / "phase2_freeze.json") == PARENT_P2 else ["parent phase2_freeze.json"]
        bad += [] if sha(Path(rec["parents"]["phase1_freeze"]["path"])) == rec["parents"]["phase1_freeze"]["sha256"] \
            else ["parent phase 1 freeze"]
        # files that are not in the record: anything added under the sealed folders (a compiled cache included) or at the top of the run root
        tr = rec["tree"]
        for sub in tr["subdirs"]:
            now = {str(p) for p in (Path(tr["run_root"]) / sub).rglob("*") if p.is_file()}
            caches = {p for p in now if "__pycache__" in Path(p).parts}
            bad += [f"NEW FILE {p}" for p in sorted(now - caches - set(rec["files"]))]
            bad += [f"NEW OR CHANGED COMPILED CACHE {p}" for p in sorted(caches) if tr["compiled_caches"].get(p) != sha(Path(p))]
        bad += [f"NEW ROOT ENTRY {e}" for e in sorted(set(os.listdir(tr["run_root"])) - set(tr["root_entries"]) - {"bench_smoke"})]
        for k in ("phase2_freeze", "phase1_freeze"):
            print(f"parent {k}: {rec['parents'][k]['sha256']}")
        for d in ("38_phase2_g1_checks.py", "39_phase2_stub_checks.py", "42_phase2_exposure_scan.py", "36_run_phase2.sh"):
            print(f"{d} sha256 {rec['files'][str((here / d).resolve())]}")
        print(f"{len(rec['files'])} files checked, {len(bad)} changed")
        for p in bad:
            print("CHANGED", p)
        return 1 if bad else 0

    if Path(a.out).exists():
        raise SystemExit(f"{a.out} exists; refusing to overwrite")
    if sha(here / "phase2_freeze.json") != PARENT_P2:
        raise SystemExit("phase2_freeze.json does not carry the recorded hash")
    root, keyp = Path(a.run_root).resolve(), Path(a.key).resolve()
    key = json.loads(keyp.read_text())
    if key["n_sampled_peaks"] != 5000 or key["task_order_seed"] != 37:
        raise SystemExit("the key does not carry the parameters of A1.2 and A1.5")
    files = {str((here / d).resolve()): sha(here / d) for d in DOCS}
    files[str(keyp)] = sha(keyp)
    for sub in SUBDIRS:
        files.update({str(root / k): v for k, v in tree(root, sub).items()})
    for d in ("38_phase2_g1_checks.py", "39_phase2_stub_checks.py"):
        print(f"{d} sha256 {files[str((here / d).resolve())]}")
    n_tasks = sum(1 for p in (root / "bench_p2").glob("T*.npz"))
    if n_tasks != 80:
        raise SystemExit(f"presented benchmark holds {n_tasks} tasks, not 80")
    record = {
        "parents": {"phase2_freeze": {"path": str(here / "phase2_freeze.json"), "sha256": PARENT_P2},
                    "phase1_freeze": {"path": str(Path(a.p1_freeze).resolve()), "sha256": sha(Path(a.p1_freeze))}},
        "parameters": {"n_sampled_peaks": key["n_sampled_peaks"], "task_order_seed": key["task_order_seed"],
                       "pool_count": key["pool_count"], "pool_cap": 46340},
        "templates_sha256": hashlib.sha256(json.dumps(key["templates"], sort_keys=True).encode()).hexdigest(),
        "bench_manifest_sha256": sha(root / "bench_p2" / "manifest.json"),
        "n_tasks": n_tasks,
        "tree": {"run_root": str(root), "subdirs": list(SUBDIRS), "root_entries": sorted(os.listdir(root)),
                 "compiled_caches": {str(p): sha(p) for sub in SUBDIRS for p in sorted((root / sub).rglob("*"))
                                     if p.is_file() and "__pycache__" in p.parts}},
        "files": files,
    }
    Path(a.out).write_text(json.dumps(record, indent=1, sort_keys=True))
    print(f"parent phase2_freeze.json {PARENT_P2}")
    print(f"parent Phase 1 freeze {record['parents']['phase1_freeze']['sha256']}")
    print(f"wrote {a.out}: {n_tasks} tasks, {len(files)} files, R = {key['pool_count']}; file sha256 {sha(Path(a.out))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
