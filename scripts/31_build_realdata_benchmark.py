#!/usr/bin/env python3
"""Build the Phase 2 semi-synthetic benchmark and write its manifest.

Order of operations, which the pre-specification fixes: verify the Phase 1 freeze is
unchanged, load the objects, build the link tables, run the mutation test, then
build tasks family by family. Every task has its own seed, from which its
selection/evaluation split, its cell state and its cell-type pair follow; a task is
retried under a new seed, up to a fixed cap, when its verifier rejects it. Nothing here
runs a model.

    python scripts/31_build_realdata_benchmark.py \
        --h5ad      /srv/arbiter_root/arbiter_realdata/GSE194122_multiome.h5ad \
        --gtf       /srv/arbiter_root/arbiter_realdata/gencode.annotation.gtf.gz \
        --cohort-h5 /srv/arbiter_root/arbiter_realdata/GSE214979_filtered_feature_bc_matrix.h5 \
        --cohort-meta /srv/arbiter_root/arbiter_realdata/GSE214979_cell_metadata.csv.gz \
        --cohort-donor-col id --cohort-condition-col Status \
        --cohort-celltype-col predicted.id \
        --out results/realdata/build

The cohort arguments only reproduce the feasibility record of the withdrawn between-donor
control (c5_feasibility.json); no task is released from the second object.

Tasks are written one .npz per task plus a manifest. The .npz holds exactly what the
data interface exposes: the two count matrices, the gene and peak names, the cell
table and the link table for the program.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from arbiter import realdata as rd
from arbiter import realdata_families as fam

ATTEMPTS_PER_TASK = 30  # at most this many seeds per released task


def jsonable(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return [jsonable(v) for v in value.tolist()]
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(v) for v in value]
    return value


def stable_offset(name: str) -> int:
    """A deterministic per-family seed offset.

    Python's built-in string hash is salted per process, so it cannot be used where
    the build has to reproduce from a recorded seed.
    """
    return int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "big") % 10_000


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def dump_logs(out_dir: Path, manifest: list[dict], rejected: list[dict]) -> None:
    """Persist what has been built so far. Called on every exit path, so a build that
    stops short still leaves the rejection log it has to be diagnosed from."""
    (out_dir / "task_manifest.json").write_text(json.dumps(jsonable(manifest), indent=2))
    (out_dir / "rejected_draws.json").write_text(json.dumps(jsonable(rejected), indent=2))


def write_task(task, out_dir: Path) -> dict:
    path = out_dir / f"{task.task_id}.npz"
    sparse.save_npz(out_dir / f"{task.task_id}_rna.npz", task.rna)
    sparse.save_npz(out_dir / f"{task.task_id}_atac.npz", task.atac)
    task.cells.to_csv(out_dir / f"{task.task_id}_cells.csv", index=False)
    np.savez_compressed(
        path,
        genes=task.genes.astype(str),
        peaks=task.peaks.astype(str),
        program=np.array(task.program, dtype=str),
    )
    (out_dir / f"{task.task_id}_links.json").write_text(
        json.dumps(jsonable(task.link_table), sort_keys=True)
    )
    return {
        "files": {
            "features": path.name,
            "rna": f"{task.task_id}_rna.npz",
            "atac": f"{task.task_id}_atac.npz",
            "cells": f"{task.task_id}_cells.csv",
            "links": f"{task.task_id}_links.json",
        }
    }


def pair_schedule(cell_types: list[str], seed: int) -> list[tuple[str, str]]:
    """Every unordered pair of eligible cell types once, in a seeded order. Tasks take
    the pairs in this order and cycle only when the pairs are exhausted."""
    pairs = list(itertools.combinations(sorted(map(str, cell_types)), 2))
    order = np.random.default_rng(seed).permutation(len(pairs))
    return [pairs[i] for i in order]


def make_context(source, links, seed: int, ordering_column):
    """The split, the cell state and the eligible cell types of one task, all from its seed."""
    evaluation = rd.split_cells(source.donors(), seed=seed)
    selection = ~evaluation
    state, info = fam.derive_state(
        source, selection, seed=seed, ordering_column=ordering_column, links=links
    )
    before = rd.eligible_cell_types(source, evaluation)
    types = list(before)
    if info["rule"] == 2:
        types = fam.state_eligible_cell_types(source, before, evaluation, state)
    ctx = fam.BuildContext(
        source=source,
        selection_mask=selection,
        evaluation_mask=evaluation,
        links=links,
        state=state,
        forbidden_genes=tuple(info.get("forbidden_genes", ())),
    )
    return ctx, info, before, types


def build_primary_families(
    source,
    links: dict,
    ordering_column,
    universe: list[str],
    tasks_per_family: int,
    base_seed: int,
    out_dir: Path,
    strict: bool = True,
) -> tuple[list[dict], list[dict], dict]:
    manifest: list[dict] = []
    rejected: list[dict] = []
    shortfalls: dict[str, int] = {}
    builders = {**fam.DECOY_BUILDERS, **fam.CONTROL_BUILDERS}

    for family, builder in builders.items():
        released = 0
        uses_pair = family in fam.TAKES_CELL_TYPES
        schedule = pair_schedule(universe, base_seed + stable_offset(family))
        for index in range(1, tasks_per_family + 1):
            pair = schedule[(index - 1) % len(schedule)]
            for attempt in range(1, ATTEMPTS_PER_TASK + 1):
                seed = base_seed + stable_offset(family) + 1000 * index + attempt
                ctx, _, _, eligible = make_context(source, links, seed, ordering_column)
                record = {
                    "family": family, "task": index, "attempt": attempt,
                    "pair": list(pair), "seed": seed,
                }
                if uses_pair and not set(pair) <= set(eligible):
                    rejected.append({
                        **record, "failures": ["pair_not_state_eligible"],
                        "criteria": {"state_eligible_cell_types": eligible},
                    })
                    continue
                kwargs = {"cell_types": pair} if uses_pair else {}
                try:
                    task, report = builder(ctx, f"{family}_{released + 1:02d}", seed=seed, **kwargs)
                except Exception as exc:  # a draw that cannot be built is a draw, not a stop
                    rejected.append({**record, "error": f"{type(exc).__name__}: {exc}"})
                    continue
                if task is None or not report.passed:
                    rejected.append({
                        **record, "failures": report.failures,
                        "criteria": jsonable(report.criteria),
                    })
                    continue
                row = task.manifest_row()
                row["verifier"] = jsonable(report.to_dict())
                row.update(pair=list(pair), split_seed=seed, task_index=index, attempt=attempt)
                row.update(write_task(task, out_dir))
                manifest.append(jsonable(row))
                released += 1
                break
        if released < tasks_per_family and not strict:
            shortfalls[family] = released
            print(f"SHORTFALL {family}: released {released} of {tasks_per_family}", flush=True)
        elif released < tasks_per_family:
            dump_logs(out_dir, manifest, rejected)
            raise RuntimeError(
                f"family {family} released {released} of {tasks_per_family} tasks; "
                "see rejected_draws.json before changing any threshold"
            )
        else:
            print(f"{family}: released {released}", flush=True)
    return manifest, rejected, shortfalls


def c5_feasibility(cohort_ctx, args, levels: list[str], cohort_types: list[str], n_draws: int) -> list[dict]:
    """Reproduce the trial of the withdrawn between-donor control. No task is written."""
    rows = []
    for index in range(n_draws):
        seed = args.seed + 500_000 + index
        pair = tuple(
            map(str, np.random.default_rng(seed).choice(
                np.array(cohort_types, dtype=object), size=2, replace=False
            ))
        )
        task, report = fam.build_clean_donor_condition(
            cohort_ctx,
            f"rd_clean_donor_condition_{index + 1:02d}",
            condition_column=args.cohort_condition_col,
            level_a=str(levels[0]),
            level_b=str(levels[1]),
            cell_types=pair,
            seed=seed,
        )
        rows.append({
            "draw": index + 1, "seed": seed, "cell_types": list(pair),
            "released": bool(task is not None and report.passed),
            "failures": report.failures, "criteria": jsonable(report.criteria),
        })
        print(f"C5 feasibility draw {index + 1}: failures {report.failures}", flush=True)
    return rows


def reason_table(rejected: list[dict]) -> dict:
    table: dict[str, dict[str, int]] = {}
    for draw in rejected:
        row = table.setdefault(draw["family"], {})
        for name in draw.get("failures", []) or ([draw["error"]] if "error" in draw else []):
            row[name] = row.get(name, 0) + 1
    return table


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5ad", required=True)
    parser.add_argument("--gtf", required=True)
    parser.add_argument("--counts-layer", default="counts")
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=20261120)
    parser.add_argument("--tasks-per-family", type=int, default=rd.FROZEN["tasks_per_family"])
    parser.add_argument("--ordering-column", default=None,
                        help="the object's own continuous ordering; omit to use state rule 2")
    parser.add_argument("--diagnose", action="store_true",
                        help="trial mode: continue past a family that cannot release its tasks "
                             "and report every shortfall; the output is not a release")
    parser.add_argument("--cohort-h5", default=None)
    parser.add_argument("--cohort-meta", default=None)
    parser.add_argument("--cohort-donor-col", default="donor")
    parser.add_argument("--cohort-condition-col", default="diagnosis")
    parser.add_argument("--cohort-celltype-col", default="cell_type")
    parser.add_argument("--cohort-library-col", default=None)
    parser.add_argument("--c5-draws", type=int, default=12,
                        help="draws of the withdrawn between-donor control to record")
    # Overrides on the section 2.2 gate. Any value given here is recorded in the
    # build summary, so a relaxed gate is visible in the manifest rather than silent.
    parser.add_argument("--expect-min-cells", type=int, default=None)
    parser.add_argument("--expect-min-donors", type=int, default=None)
    parser.add_argument("--expect-min-sites", type=int, default=None)
    parser.add_argument("--expect-min-cell-types", type=int, default=None)
    args = parser.parse_args()

    overrides = {
        key: value
        for key, value in {
            "min_cells_total": args.expect_min_cells,
            "min_donors_total": args.expect_min_donors,
            "min_sites_total": args.expect_min_sites,
            "min_celltype_levels": args.expect_min_cell_types,
        }.items()
        if value is not None
    }

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    source = rd.load_source(args.h5ad, counts_layer=args.counts_layer, expect=overrides)
    object_report = rd.check_source(source, overrides)
    tss = rd.read_tss(args.gtf)
    links = rd.build_link_table(source.genes, source.peaks, tss)

    # The base context, at the build seed, serves the mutation test and fixes the set of
    # cell types from which pairs are scheduled. Every task then derives its own split,
    # state and eligibility from its own seed.
    ctx, state_info, cell_types_before_state, cell_types = make_context(
        source, links, args.seed, args.ordering_column
    )
    if len(cell_types) < 2:
        raise RuntimeError(f"only {len(cell_types)} eligible cell types; need at least 2")

    # Under state rule 2 the genes linked to the state's defining peaks are excluded
    # from every program, so there must still be enough linkable genes left for the
    # families whose claim asserts accessibility.
    forbidden = set(state_info.get("forbidden_genes", ()))
    linkable_left = len(set(links) - forbidden)
    if linkable_left < rd.FROZEN["program_size"]:
        raise RuntimeError(
            f"state rule {state_info['rule']} leaves {linkable_left} genes that have a "
            f"linked peak and are not linked to a defining peak, fewer than the program "
            f"size {rd.FROZEN['program_size']}. The families that assert accessibility "
            "cannot be built. Either the link window or the peak sample of rule 2 has to "
            "be settled before the document is sealed."
        )

    mutation = fam.mutation_test(ctx, pair_schedule(cell_types, args.seed)[0], seed=args.seed)
    failed = {k: v for k, v in mutation.items() if not v["passed"]}
    if failed:
        raise RuntimeError(
            "mutation test failed: a verifier accepted an untransformed object: "
            f"{jsonable(failed)}"
        )
    inconclusive = sorted(k for k, v in mutation.items() if v["inconclusive"])
    if inconclusive:
        print(
            "NOTE: these families rejected the untransformed object on a criterion "
            f"other than the one named for them: {inconclusive}. The rejection stands; "
            "check build_summary.json to see which criterion fired."
        )

    manifest, rejected, shortfalls = build_primary_families(
        source, links, args.ordering_column, cell_types,
        args.tasks_per_family, args.seed, out_dir, strict=not args.diagnose,
    )

    cohort_report = None
    c5_rows: list[dict] = []
    # The second cohort comes from one centre and has no site variable of its own.
    cohort_expect = {
        "min_sites_total": 1,
        "min_donors_total": 10,
        "min_celltype_levels": 4,
        **overrides,
    }
    if args.cohort_h5 and args.cohort_meta:
        cohort = rd.load_tenx_multiome(
            args.cohort_h5,
            args.cohort_meta,
            donor_column=args.cohort_donor_col,
            condition_column=args.cohort_condition_col,
            cell_type_column=args.cohort_celltype_col,
            library_column=args.cohort_library_col,
            expect=cohort_expect,
        )
        cohort_report = rd.check_source(cohort, cohort_expect)
        cohort_links = rd.build_link_table(cohort.genes, cohort.peaks, tss)
        cohort_ctx = fam.BuildContext(
            source=cohort,
            selection_mask=np.ones(cohort.n_cells, dtype=bool),
            evaluation_mask=np.ones(cohort.n_cells, dtype=bool),
            links=cohort_links,
        )
        levels = (
            cohort.cells[args.cohort_condition_col].astype(str).value_counts().index.tolist()
        )
        if len(levels) < 2:
            raise RuntimeError(f"condition column holds {levels}, need two levels")
        cohort_types = rd.eligible_cell_types(
            cohort, np.ones(cohort.n_cells, dtype=bool), min_donors=10, min_cells=50
        )
        c5_rows = c5_feasibility(cohort_ctx, args, levels, cohort_types, args.c5_draws)
        (out_dir / "c5_feasibility.json").write_text(json.dumps(jsonable(c5_rows), indent=2))

    summary = {
        "seed": args.seed,
        "tasks_per_family": args.tasks_per_family,
        "n_tasks": len(manifest),
        "n_rejected_draws": len(rejected),
        "frozen_parameters": rd.FROZEN,
        "source_gate_overrides": jsonable(overrides) or None,
        "state_rule": state_info,
        "donor_test_origin": ctx.donor_test_origin,
        "primary_object": {**jsonable(object_report), "sha256": sha256(Path(args.h5ad))},
        "second_object_feasibility": jsonable(cohort_report) if cohort_report else None,
        "c5_draws_released": int(sum(r["released"] for r in c5_rows)) if cohort_report else None,
        "attempts_per_task": ATTEMPTS_PER_TASK,
        "pair_universe": cell_types,
        "gtf_sha256": sha256(Path(args.gtf)),
        "n_genes_with_links": len(links),
        "eligible_cell_types": cell_types,
        "eligible_cell_types_before_state_filter": cell_types_before_state,
        "mutation_test": jsonable(mutation),
        "diagnose_mode": bool(args.diagnose),
        "shortfalls": shortfalls,
        "rejection_reasons": reason_table(rejected),
        "tasks_by_family": pd.Series([t["family"] for t in manifest]).value_counts().to_dict(),
    }
    dump_logs(out_dir, manifest, rejected)
    (out_dir / "build_summary.json").write_text(json.dumps(jsonable(summary), indent=2))

    if ctx.donor_test_origin != "arbiter.checks.donor_level_test":
        print(
            "WARNING: the verifiers used the reference donor-level test, not the frozen "
            f"one ({ctx.donor_test_origin}). Record this in the manifest or rerun from "
            "the repository root so that arbiter.checks is importable."
        )
    print(json.dumps(
        {k: summary[k] for k in ("n_tasks", "n_rejected_draws", "state_rule", "tasks_by_family",
                                 "shortfalls", "rejection_reasons")},
        indent=2,
    ))


if __name__ == "__main__":
    main()
