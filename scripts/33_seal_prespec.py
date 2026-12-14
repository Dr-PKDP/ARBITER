#!/usr/bin/env python3
"""Seal the Phase 2 pre-specification: record the SHA-256 of the document and of every
input and code file it depends on, before any task is generated.

    python scripts/33_seal_prespec.py --out phase2_seal.json

The seal file is written once; the script refuses to overwrite an existing seal.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_FILES = {
    "prespecification": "prespec_realdata_v1.md",
    "source_object_gz": "GSE194122_openproblems_neurips2021_multiome_BMMC_processed.h5ad.gz",
    "source_object": "GSE194122_openproblems_neurips2021_multiome_BMMC_processed.h5ad",
    "annotation": "gencode.v32.annotation.gtf.gz",
    "cohort_matrix": "GSE214979_filtered_feature_bc_matrix.h5",
    "cohort_metadata": "GSE214979_cell_metadata.csv.gz",
    "phase1_verification": "phase1_verify_before_phase2_build.txt",
    "state_balance_diagnostic": "state_balance.json",
    "state_balance_first_rule": "state_balance_first_rule.json",
    "state_signal_diagnostic": "state_signal.json",
    "object_report": "object_report2.json",
    "code_realdata": "arbiter/realdata.py",
    "code_realdata_families": "arbiter/realdata_families.py",
    "code_inspect": "30_inspect_realdata_object.py",
    "code_build": "31_build_realdata_benchmark.py",
    "code_state_balance": "32_check_state_balance.py",
    "code_state_signal": "34_diagnose_state_signal.py",
    "code_seal": "33_seal_prespec.py",
}


def sha256(path: Path, chunk: int = 1 << 22) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--only", nargs="+", default=None,
        help="hash only these files (an addendum to an existing seal)",
    )
    args = parser.parse_args()

    out = Path(args.out)
    if out.exists():
        sys.exit(f"{out} exists; a seal is written once and is not overwritten")

    root = Path(args.root)
    entries, missing = {}, []
    files = DEFAULT_FILES if args.only is None else {Path(n).name: n for n in args.only}
    for label, name in files.items():
        path = root / name
        if not path.is_file():
            missing.append(name)
            continue
        entries[label] = {"file": name, "bytes": path.stat().st_size, "sha256": sha256(path)}
    if missing:
        sys.exit("cannot seal, missing: " + ", ".join(missing))

    seal = {
        "sealed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "stage": "before task generation",
        "kind": "seal" if args.only is None else "addendum",
        "files": entries,
    }
    out.write_text(json.dumps(seal, indent=2, sort_keys=True))
    print(f"wrote {out}")
    for label, row in entries.items():
        print(f"{row['sha256']}  {row['file']}")


if __name__ == "__main__":
    main()
