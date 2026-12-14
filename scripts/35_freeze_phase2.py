"""Freeze the released Phase 2 benchmark.

Hashes every file of the build directory, the seal, the build summary and the
code that produced them, checks the release counts, and writes a manifest.
The manifest is never overwritten. With --verify the recorded hashes are
compared with the files on disk.
"""
import argparse
import collections
import hashlib
import json
import os
import sys

EXPECTED_FAMILIES = 10
EXPECTED_PER_FAMILY = 8
CODE = [
    "arbiter/realdata.py",
    "arbiter/realdata_families.py",
    "31_build_realdata_benchmark.py",
    "32_check_state_balance.py",
    "33_seal_prespec.py",
    "34_diagnose_state_signal.py",
    "prespec_realdata_v1.md",
]
RECORDS = ["phase2_seal.json"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def collect(build_dir, root):
    files = {}
    for name in sorted(os.listdir(build_dir)):
        p = os.path.join(build_dir, name)
        if os.path.isfile(p):
            files[os.path.join(os.path.basename(build_dir), name)] = sha256(p)
    for rel in CODE + RECORDS:
        p = os.path.join(root, rel)
        if os.path.exists(p):
            files[rel] = sha256(p)
        else:
            sys.exit(f"missing required file: {rel}")
    return files


def release_counts(build_dir):
    counts = collections.Counter()
    for name in os.listdir(build_dir):
        if name.endswith("_cells.csv"):
            counts[name[: name.rfind("_", 0, name.rfind("_cells"))]] += 1
    return dict(sorted(counts.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", default="build_final")
    ap.add_argument("--out", default="phase2_freeze.json")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    root = os.getcwd()

    if args.verify:
        rec = json.load(open(args.out))
        bad = []
        for rel, digest in rec["files"].items():
            p = os.path.join(root, rel)
            if not os.path.exists(p) or sha256(p) != digest:
                bad.append(rel)
        print(f"{len(rec['files'])} files checked, {len(bad)} changed")
        for rel in bad:
            print("CHANGED", rel)
        sys.exit(1 if bad else 0)

    if os.path.exists(args.out):
        sys.exit(f"{args.out} exists; refusing to overwrite")

    counts = release_counts(args.build_dir)
    if len(counts) != EXPECTED_FAMILIES or any(
        v != EXPECTED_PER_FAMILY for v in counts.values()
    ):
        sys.exit(f"release counts do not match the pre-specification: {counts}")

    summary_path = os.path.join(args.build_dir, "build_summary.json")
    summary = json.load(open(summary_path))
    files = collect(args.build_dir, root)
    record = {
        "n_tasks": sum(counts.values()),
        "release_counts": counts,
        "build_summary_sha256": files[os.path.join(args.build_dir, "build_summary.json")],
        "seal_sha256": files["phase2_seal.json"],
        "files": files,
    }
    with open(args.out, "w") as fh:
        json.dump(record, fh, indent=1, sort_keys=True)
    print(f"wrote {args.out}: {record['n_tasks']} tasks, {len(files)} files")
    print("summary keys:", sorted(summary.keys()))


if __name__ == "__main__":
    main()
