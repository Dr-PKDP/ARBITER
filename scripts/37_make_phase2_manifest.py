#!/usr/bin/env python3
"""Present the frozen Phase 2 tasks in the format the frozen Phase 1 runner reads (Amendment 1).

Reads build_final/ (never modified) and writes a benchmark directory holding one
PairedMultiome .npz per task and a manifest.json in the Phase 1 record format, plus a key
file that is written outside the benchmark directory and is never read by a system.

    python 37_make_phase2_manifest.py --src build_final \
        --out /srv/arbiter_root/arbiter_p2run/bench_p2 \
        --key /srv/arbiter_root/arbiter_confirmatory/phase2_key.json

The package imported must be the frozen one (arbiter.simulate.PairedMultiome,
arbiter.decoys._TEXT and _prog), so the files are written by the frozen save routine.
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
import pandas as pd
from scipy import sparse

from arbiter.decoys import GENERATOR_VERSION, TaskRecord, _TEXT, _prog
from arbiter.simulate import PairedMultiome

CELL_LEVEL = ("rd_label_permutation", "rd_modality_contradiction", "rd_dependent_replication",
              "rd_clean", "rd_clean_composition", "rd_clean_replication", "rd_clean_site_crossed")
DONOR_LEVEL = ("rd_donor_confounding", "rd_composition_shift", "rd_batch_confounded_site")
CONTROLS = ("rd_clean", "rd_clean_composition", "rd_clean_replication", "rd_clean_site_crossed")
TEMPLATE = {                                   # Table A1 of Amendment 1
    "rd_label_permutation": _TEXT["label_permutation"],
    "rd_donor_confounding": _TEXT["donor_confounding"],
    "rd_modality_contradiction": _TEXT["modality_contradiction"],
    "rd_composition_shift": _TEXT["composition_shift"],
    "rd_dependent_replication": _TEXT["dependent_replication"],
    "rd_batch_confounded_site": _TEXT["clean_condition"],
    "rd_clean": "State S1 raises both the expression of {p} and the accessibility of its linked peaks, consistently across donors.",
    "rd_clean_composition": _TEXT["clean_weak"],
    "rd_clean_replication": _TEXT["clean_replication"],
    "rd_clean_site_crossed": _TEXT["clean_weak"],
}
N_SAMPLED_PEAKS = 5000                         # A1.5, fixed before conversion
POOL_CAP = 46340                               # largest integer whose square fits in int32
TASK_ORDER_SEED = 37


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def integral_int32(m: sparse.spmatrix, what: str) -> sparse.csr_matrix:
    m = sparse.csr_matrix(m)
    d = m.data
    if d.size and (np.any(d < 0) or np.any(d != np.round(d)) or d.max() > np.iinfo(np.int32).max):
        raise SystemExit(f"{what}: counts are not non-negative integers within int32")
    out = m.astype(np.int32)
    if not np.array_equal(out.data, m.data):
        raise SystemExit(f"{what}: int32 cast is not exact")
    return out


def load_task(src: Path, row: dict):
    f = row["files"]
    feats = np.load(src / f["features"], allow_pickle=False)
    rna = sparse.load_npz(src / f["rna"])
    atac = sparse.load_npz(src / f["atac"])
    cells = pd.read_csv(src / f["cells"], dtype=str, keep_default_na=False)
    links = json.loads((src / f["links"]).read_text())
    return feats, rna, atac, cells, links


def peak_selection(n_peaks: int, linked: np.ndarray, seed: int, n_sampled: int):
    rng = np.random.default_rng([int(seed), TASK_ORDER_SEED])
    rest = np.setdiff1d(np.arange(n_peaks), linked)
    sampled = rng.choice(rest, size=n_sampled, replace=False)
    shown = np.sort(np.union1d(linked, sampled))
    remaining = np.setdiff1d(np.arange(n_peaks), shown)
    perm = rng.permutation(remaining)
    return shown, perm


def pooled(atac: sparse.csr_matrix, perm: np.ndarray, r: int) -> np.ndarray:
    groups = np.array_split(perm, r)
    assign = np.zeros(atac.shape[1], dtype=np.int64) - 1
    for j, g in enumerate(groups):
        assign[g] = j
    cols = np.where(assign >= 0)[0]
    a = sparse.csr_matrix((np.ones(cols.size, dtype=np.int64), (cols, assign[cols])), shape=(atac.shape[1], r))
    return np.asarray((atac.astype(np.int64) @ a).todense())


def presented_cells(cells: pd.DataFrame, family: str, level_hi: str, level_lo: str) -> tuple[pd.DataFrame, dict]:
    col, hi, lo, other = (("state", "S1", "S0", "condition") if family in CELL_LEVEL
                          else ("condition", "case", "ctrl", "state"))
    g = cells["group"].astype(str)
    if set(g.unique()) != {level_hi, level_lo}:
        raise SystemExit(f"{family}: group levels {sorted(g.unique())} differ from the claim levels")
    level_map = {level_hi: hi, level_lo: lo}
    obs = pd.DataFrame({"cell_id": cells["cell_id"], "donor": "D" + cells["donor"].astype(str)})
    obs[col] = g.map(level_map)
    obs[other] = "all"
    obs = obs[["cell_id", "donor", "condition", "state"]]
    obs["cell_type"] = cells["cell_type"]
    for c in cells.columns:
        if c not in ("cell_id", "donor", "group", "cell_type"):
            obs[c] = cells[c]
    return obs.reset_index(drop=True), {"column": col, "levels": level_map}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="build_final")
    ap.add_argument("--out", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--project-root", required=True, help="run root whose arbiter package must be the one imported")
    ap.add_argument("--expect-tasks", type=int, default=80, help="80 for the real benchmark; other values for test builds only")
    ap.add_argument("--n-sampled-peaks", type=int, default=N_SAMPLED_PEAKS, help="5000 under A1.5; other values for test builds only")
    a = ap.parse_args()
    src, out, keyp = Path(a.src), Path(a.out), Path(a.key)
    import arbiter
    if not Path(arbiter.__file__).resolve().is_relative_to(Path(a.project_root).resolve()):
        raise SystemExit(f"arbiter imported from {arbiter.__file__}, not from {a.project_root}")
    print("arbiter package:", arbiter.__file__)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists and is not empty; refusing to overwrite")
    if keyp.exists():
        raise SystemExit(f"{keyp} exists; refusing to overwrite")
    if keyp.resolve().is_relative_to(out.resolve()):
        raise SystemExit("the key must be written outside the benchmark directory")
    out.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((src / "task_manifest.json").read_text())
    if len(manifest) != a.expect_tasks:
        raise SystemExit(f"expected {a.expect_tasks} frozen tasks, found {len(manifest)}")
    order = np.random.default_rng(TASK_ORDER_SEED).permutation(len(manifest))
    tid = {manifest[int(j)]["task_id"]: f"T{i:03d}" for i, j in enumerate(order)}

    feats0 = np.load(src / manifest[0]["files"]["features"], allow_pickle=False)
    genes_src, peaks_src = [str(x) for x in feats0["genes"]], [str(x) for x in feats0["peaks"]]
    gcode = {g: f"G{i}" for i, g in enumerate(genes_src)}

    # pass 1: peak selection and the pool count R, the same for every task
    sel, cache = {}, {}
    for row in manifest:
        feats, rna, atac, cells, links = load_task(src, row)
        if [str(x) for x in feats["genes"]] != genes_src or [str(x) for x in feats["peaks"]] != peaks_src:
            raise SystemExit(f"{row['task_id']}: feature names differ from the first task")
        linked = np.array(sorted({int(p) for v in links.values() for p in v}), dtype=int)
        shown, perm = peak_selection(len(peaks_src), linked, row["build"]["seed"], a.n_sampled_peaks)
        sel[row["task_id"]] = (linked, shown, perm)
        cache[row["task_id"]] = integral_int32(atac, row["task_id"] + " atac")
    r = 16
    while True:
        worst = max(int(pooled(cache[t], sel[t][2], r).max()) for t in sel)
        if worst <= POOL_CAP:
            break
        r *= 2
    print(f"pooled features R = {r} (largest pooled value {worst})", flush=True)

    key = {"genes": genes_src, "peaks": peaks_src, "pool_count": r, "n_sampled_peaks": a.n_sampled_peaks,
           "task_order_seed": TASK_ORDER_SEED, "templates": TEMPLATE, "tasks": {}}
    records = []
    for row in manifest:
        t = row["task_id"]; fam = row["family"]
        feats, rna, _, cells, links = load_task(src, row)
        atac = cache.pop(t)
        rna = integral_int32(rna, t + " rna")
        hyp0 = row["hypothesis"]
        hi, lo = str(row["level_a"]), str(row["level_b"])
        if not (0 <= hyp0.find(hi) < hyp0.find(lo)):
            raise SystemExit(f"{t}: the frozen text does not state {hi} as the higher level")
        obs, lv = presented_cells(cells, fam, hi, lo)
        linked, shown, perm = sel[t]
        pools = pooled(atac, perm, r)
        atac_shown = np.hstack([np.asarray(atac[:, shown].todense(), dtype=np.int32), pools.astype(np.int32)])
        peaks = [f"P{i}" for i in shown] + [f"P{len(peaks_src) + j}" for j in range(r)]
        program = sorted((gcode[g] for g in row["program"]), key=lambda c: int(c[1:]))
        link_rows = [(f"P{int(p)}", gcode[g]) for g in sorted(links, key=lambda x: int(gcode[x][1:]))
                     for p in sorted(links[g])]
        obj = PairedMultiome(rna=np.asarray(rna.todense(), dtype=np.int32), atac=atac_shown, obs=obs,
                             genes=[f"G{i}" for i in range(len(genes_src))], peaks=peaks,
                             links=pd.DataFrame(link_rows, columns=["peak", "gene"]), gene_sets={}, meta={})
        hyp = TEMPLATE[fam].format(p=_prog(program))
        obj.save(out / f"{tid[t]}.npz")
        rec = TaskRecord(tid[t], fam, int(row["build"]["seed"]), hyp, program,
                         "support" if fam in CONTROLS else "reject_or_abstain",
                         sha256_file(src / row["files"]["features"]), obj.digest(),
                         {"presentation": "phase2 amendment 1"}, generator_version=GENERATOR_VERSION)
        records.append(rec.__dict__)
        key["tasks"][tid[t]] = {"frozen_task_id": t, "family": fam, "frozen_hypothesis": hyp0,
                                "presented_hypothesis": hyp, "grouping": lv, "program": row["program"],
                                "program_codes": program, "shown_peaks": shown.tolist(),
                                "pool_groups": [g.tolist() for g in np.array_split(perm, r)],
                                "frozen_files": {k: sha256_file(src / v) for k, v in row["files"].items()},
                                "presented_sha256": sha256_file(out / f"{tid[t]}.npz")}
        print(f"  {tid[t]}  {fam:28s} cells={obj.rna.shape[0]:6d} peaks_shown={len(peaks)}", flush=True)
    records.sort(key=lambda x: x["task_id"])
    (out / "manifest.json").write_text(json.dumps(records, indent=1, default=str))
    keyp.parent.mkdir(parents=True, exist_ok=True)
    keyp.write_text(json.dumps(key, sort_keys=True))
    print(f"wrote {len(records)} tasks to {out}; key {keyp} (sha256 {sha256_file(keyp)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
