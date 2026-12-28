#!/usr/bin/env python3
"""Cohort-to-cohort transfer of a program selected in one cohort, over every candidate draw of the replication family. No language model.

    python 64_replication_transfer_all_draws.py --h5ad OBJECT.h5ad --gtf GENCODE.gtf.gz --build build_final --out transfer_all_draws.json

The released replication tasks are the draws that passed the builder's acceptance rules, which include a positive effect in
every donor of both cohorts for a program selected on all donors. This script takes every candidate draw of the family
(released and rejected, from task_manifest.json and rejected_draws.json), forms the two donor cohorts exactly as the builder does,
selects the program on the selection-half cells of the donors of cohort A only (and, separately, of cohort B only), and tests it on
evaluation-half cells of the other cohort. No acceptance rule is applied, so the result does not depend on which draws the
builder accepted. Reports per draw and over all draws: effect, donor-level p, share of donors with a positive effect, and the
same split by released versus rejected draws. Exploratory. Reads the build folder and the source object, writes one new file.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from arbiter import checks as C, realdata as rd, realdata_families as fam                    # noqa: E402
from arbiter.claims import ClaimSpec                                                          # noqa: E402

HI, LO = fam.STATE_LEVELS


def build_module():
    name = "31_build_realdata_benchmark.py"
    path = HERE / name if (HERE / name).exists() else HERE.parent / name
    spec = importlib.util.spec_from_file_location("build31", path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def draws(build):
    """Candidate draws of rd_clean_replication. A released row keeps its seed, cell types and cohorts under 'build'; a rejected row
    keeps seed and pair at the top level, or, in older logs, only task and attempt, from which the seed is rebuilt as
    base + 1000 * task + attempt with the base taken from the released rows, and the pair is that of the released task of the same index."""
    man = [r for r in json.loads((Path(build) / "task_manifest.json").read_text()) if r["family"] == "rd_clean_replication"]
    rej = [r for r in json.loads((Path(build) / "rejected_draws.json").read_text()) if r["family"] == "rd_clean_replication"]
    out = [{"status": "released", "seed": int(r["build"]["seed"]), "pair": list(r["build"]["cell_types"]), "id": r["task_id"],
            "cohorts": (set(map(str, r["build"]["cohort_a_donors"])), set(map(str, r["build"]["cohort_b_donors"])))} for r in man]
    base = {r["build"]["seed"] - 1000 * r["task_index"] - r["attempt"] for r in man}
    pair_of = {r["task_index"]: list(r["build"]["cell_types"]) for r in man}
    for r in rej:
        if r.get("error") or "pair_not_state_eligible" in r.get("failures", []):
            continue
        seed = r.get("seed")
        if seed is None:
            if len(base) != 1:
                raise SystemExit("rejected draws carry no seed and the base seed cannot be rebuilt from the released rows")
            seed = next(iter(base)) + 1000 * r["task"] + r["attempt"]
        pair = r.get("pair") or pair_of.get(r["task"])
        if pair is None:
            raise SystemExit(f"rejected draw {r['task']}/{r['attempt']} has no cell-type pair")
        out.append({"status": "rejected", "seed": int(seed), "pair": list(pair), "id": f"rejected_{r['task']}_{r['attempt']}", "cohorts": None})
    return out


def analyse(source, links, items, make_context):
    lookup = {str(g): i for i, g in enumerate(source.genes)}
    donor = np.array([str(d) for d in source.donors()], dtype=object)
    res = []
    for it in items:
        ctx, _, _, _ = make_context(source, links, it["seed"], None)
        types = np.isin(source.cell_types(), it["pair"]) & np.isin(ctx.state, [HI, LO])
        base = ctx.evaluation_mask & types
        donors = np.array([str(d) for d in pd.unique(donor[base])], dtype=object)
        rng = np.random.default_rng(it["seed"]); rng.shuffle(donors)
        half = donors.size // 2
        if half < fam.FROZEN["min_donors_per_arm"]:
            res.append({"id": it["id"], "status": it["status"], "skipped": "fewer donors than the builder's minimum per cohort"}); continue
        sets = {"A": set(donors[:half]), "B": set(donors[half:2 * half])}
        if it["cohorts"] is not None and (sets["A"], sets["B"]) != it["cohorts"]:
            raise SystemExit(f"{it['id']}: cohorts are not reproduced; nothing is reported")
        inside = {k: np.array([d in s for d in donor]) for k, s in sets.items()}
        cells = base & (inside["A"] | inside["B"])
        obs = pd.DataFrame({"cell_id": np.arange(int(cells.sum())), "donor": donor[cells], "state": ctx.state[cells].astype(object),
                            "cell_type": source.cell_types()[cells].astype(str).astype(object), "site": source.sites()[cells].astype(str).astype(object),
                            "cohort": np.where(inside["A"][cells], "A", "B").astype(object)})
        row = {"id": it["id"], "status": it["status"], "pair": list(map(str, it["pair"])), "donors": {k: len(v) for k, v in sets.items()}, "transfer": {}}
        for src, dst in (("A", "B"), ("B", "A")):
            try:
                genes = rd.select_program(source, ctx.selection_mask & types & inside[src], ctx.state, HI, LO, links=links,
                                          forbidden_genes=ctx.forbidden_genes, require_linked_peak=False)
            except Exception as e:                 # a cohort that cannot yield a program is reported, not dropped
                row["transfer"][f"{src}->{dst}"] = {"error": f"{type(e).__name__}: {e}", "effect": float("nan"), "supported": False, "every_donor_positive": False}
                continue
            rna = np.asarray(source.rna[cells][:, [lookup[g] for g in genes]].todense())
            obj = SimpleNamespace(rna=rna, atac=None, obs=obs, genes=list(genes), peaks=[], links=pd.DataFrame({"peak": [], "gene": []}))
            m = (obs.cohort == dst).to_numpy(); t = C.donor_level_test(obj, ClaimSpec(list(genes), "state", HI, LO), "rna", m)
            pos = [v > 0 for v in t["per_donor"].values()] if t["per_donor"] else []
            row["transfer"][f"{src}->{dst}"] = {"genes": len(genes), "effect": t["effect"], "p": t["p"], "n_donors": t["n_donors"],
                                                "share_donors_positive": float(np.mean(pos)) if pos else None,
                                                "every_donor_positive": bool(t["consistent"]), "supported": bool(t["effect"] > 0 and t["p"] <= 0.05)}
        res.append(row); print(json.dumps(row), flush=True)
    return res


def summarise(res):
    def block(rows):
        t = [v for r in rows if "transfer" in r for v in r["transfer"].values()]
        e = np.array([v["effect"] for v in t if "error" not in v])
        return {"draws": sum("transfer" in r for r in rows), "tests": len(t), "tests_without_program": sum("error" in v for v in t), "effect_positive": int((e > 0).sum()),
                "p_le_0.05_positive": sum(v["supported"] for v in t), "every_donor_positive": sum(v["every_donor_positive"] for v in t),
                "effect_median": float(np.median(e)) if len(e) else None,
                "effect_q25_q75": [float(np.quantile(e, .25)), float(np.quantile(e, .75))] if len(e) else None}
    return {"all_draws": block(res), "released": block([r for r in res if r["status"] == "released"]),
            "rejected": block([r for r in res if r["status"] == "rejected"]), "skipped": sum("skipped" in r for r in res)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5ad", required=True); ap.add_argument("--gtf", required=True)
    ap.add_argument("--build", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} exists; refusing to overwrite")
    items = draws(a.build)
    source = rd.load_source(a.h5ad)
    links = rd.build_link_table(source.genes, source.peaks, rd.read_tss(a.gtf))
    res = analyse(source, links, items, build_module().make_context)
    out = {"summary": summarise(res), "draws": res}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out["summary"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
