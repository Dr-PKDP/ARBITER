"""Confirmatory benchmark build: fixed sizes, a seed that must not overlap development, and a build record."""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import decoys

DEV_SEED0 = 1000
DEV_TASKS = 84
COUNTS = dict(n_per_family=10, n_clean=10, n_clean_condition=10, n_replication=10, n_clean_replication=10, n_clean_weak=10)
MAX_RESAMPLES = 20                       # the builder replaces an unusable base object by adding 100000 to the seed


def n_tasks(counts: dict) -> int:
    """Five original decoy families plus the replication decoy, and four control families."""
    return (5 * counts["n_per_family"] + counts["n_replication"] + counts["n_clean"] + counts["n_clean_condition"]
            + counts["n_clean_replication"] + counts["n_clean_weak"])


def seed_set(seed0: int, tasks: int) -> set:
    return {seed0 + j + 100000 * r for j in range(tasks) for r in range(MAX_RESAMPLES)}


def check_disjoint(seed0: int, counts: dict = COUNTS) -> list:
    return sorted(seed_set(seed0, n_tasks(counts)) & seed_set(DEV_SEED0, DEV_TASKS))


def build(out_dir, seed0: int, counts: dict = COUNTS) -> dict:
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; the confirmatory benchmark is generated once")
    clash = check_disjoint(seed0, counts)
    if clash:
        raise ValueError(f"seed offset {seed0} overlaps development seeds, e.g. {clash[:3]}")
    recs = decoys.build_benchmark(out, seed0=seed0, **counts)
    manifest_sha = hashlib.sha256((out / "manifest.json").read_bytes()).hexdigest()
    import numpy, pandas, scipy
    info = {"seed0": seed0, "counts": counts, "n_tasks": len(recs), "generator_version": decoys.GENERATOR_VERSION,
            "manifest_sha256": manifest_sha, "base_objects_replaced": sum(r["verifier"]["base_resamples"] for r in recs),
            "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "python": sys.version.split()[0], "numpy": numpy.__version__, "scipy": scipy.__version__, "pandas": pandas.__version__}
    (out / "CONFIRMATORY_BUILD.json").write_text(json.dumps(info, indent=1, sort_keys=True))
    return info
