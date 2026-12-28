#!/usr/bin/env python3
"""rd_clean_replication with the gene program selected on the donors of one cohort only. No language model.

    python 57_phase2_donor_disjoint_program.py --h5ad OBJECT.h5ad --gtf GENCODE.gtf.gz --build build_final --out donor_disjoint.json

In the released tasks one program is selected on the selection-half cells of all donors. For the same split, state, cell
types and donor partition of each released task this script selects the program three times: on all donors (which must
reproduce the released program, otherwise the script stops), on the donors of cohort A, and on the donors of cohort B. It
then reports, on evaluation-half cells,
  transfer   the donor-level test in one cohort of the program selected on the other, whose donors had no part in selection;
  framework  the frozen framework's verdict on the replication claim for each of the three programs.
Exploratory. Reads the build folder and the source object, writes one new file and prints it.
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
from arbiter import checks as C, oracle as O, realdata as rd, realdata_families as fam      # noqa: E402
from arbiter.claims import ClaimSpec                                                        # noqa: E402

HI, LO = fam.STATE_LEVELS


def build_module():
    name = "31_build_realdata_benchmark.py"
    path = HERE / name if (HERE / name).exists() else HERE.parent / name
    spec = importlib.util.spec_from_file_location("build31", path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def analyse(source, links, rows, make_context):
    out = {}
    lookup = {str(g): i for i, g in enumerate(source.genes)}
    donor = np.array([str(d) for d in source.donors()], dtype=object)
    for row in rows:
        b = row["build"]
        ctx, _, _, _ = make_context(source, links, b["seed"], None)
        types = np.isin(source.cell_types(), b["cell_types"]) & np.isin(ctx.state, [HI, LO])
        sets = {"A": set(map(str, b["cohort_a_donors"])), "B": set(map(str, b["cohort_b_donors"]))}
        inside = {k: np.array([d in s for d in donor]) for k, s in sets.items()}

        def program(mask):
            return rd.select_program(source, ctx.selection_mask & types & mask, ctx.state, HI, LO, links=links,
                                     forbidden_genes=ctx.forbidden_genes, require_linked_peak=False)
        progs = {"all donors": program(np.ones(len(donor), bool)), "cohort A": program(inside["A"]), "cohort B": program(inside["B"])}
        if progs["all donors"] != list(row["program"]):
            raise SystemExit(f"{row['task_id']}: the released program is not reproduced; nothing is reported")
        cells = ctx.evaluation_mask & types & (inside["A"] | inside["B"])
        obs = pd.DataFrame({"cell_id": np.arange(int(cells.sum())), "donor": donor[cells], "state": ctx.state[cells].astype(object),
                            "cell_type": source.cell_types()[cells].astype(str).astype(object), "site": source.sites()[cells].astype(str).astype(object),
                            "cohort": np.where(inside["A"][cells], "A", "B").astype(object)})
        res = {"pair": b["cell_types"], "donors": {k: len(v) for k, v in sets.items()},
               "genes_shared_A_B": len(set(progs["cohort A"]) & set(progs["cohort B"])),
               "genes_shared_with_released": {k: len(set(progs[k]) & set(progs["all donors"])) for k in ("cohort A", "cohort B")},
               "tests": [], "framework": {}}
        for name, genes in progs.items():
            rna = np.asarray(source.rna[cells][:, [lookup[g] for g in genes]].todense())
            obj = SimpleNamespace(rna=rna, atac=None, obs=obs, genes=list(genes), peaks=[], links=pd.DataFrame({"peak": [], "gene": []}))
            for k in ("A", "B"):
                m = (obs.cohort == k).to_numpy(); s = ClaimSpec(list(genes), "state", HI, LO)
                t = C.donor_level_test(obj, s, "rna", m); st = C.stratified(obj, s, "rna", m)
                res["tests"].append({"program_from": name, "tested_in": k, "donors_unseen_in_selection": name == f"cohort {'B' if k == 'A' else 'A'}",
                                     "effect": t["effect"], "p": t["p"], "n_donors": t["n_donors"], "every_donor_positive": t["consistent"],
                                     "centred": [{"column": r["covariate"], "effect": r["effect"], "p": r["p"]} for r in st["strata"]], "centring_passes": st["pass"]})
            r = O.evaluate(obj, ClaimSpec(list(genes), "state", HI, LO, replication=True))
            res["framework"][name] = {"verdict": r.verdict, "tier": r.tier, "units": r.n_independent_units, "reasons": r.reasons}
        out[row["task_id"]] = res
        un = [t for t in res["tests"] if t["donors_unseen_in_selection"]]
        print(f"{row['task_id']}  A/B genes shared {res['genes_shared_A_B']}/15  transfer p " + ", ".join(f"{t['program_from'][-1]}->{t['tested_in']} {t['effect']:+.3f} p={t['p']:.3g} centring {'pass' if t['centring_passes'] else 'fail'}" for t in un) +
              "  framework " + ", ".join(f"{k}: {v['verdict']}" for k, v in res["framework"].items()), flush=True)
    un = [t for r in out.values() for t in r["tests"] if t["donors_unseen_in_selection"]]
    summary = {"tasks": len(out), "transfer_tests": len(un), "transfer_effect_positive": sum(t["effect"] > 0 for t in un),
               "transfer_p_le_0.05": sum(t["effect"] > 0 and t["p"] <= 0.05 for t in un), "transfer_every_donor_positive": sum(t["every_donor_positive"] for t in un),
               "transfer_centring_passes": sum(t["centring_passes"] for t in un),
               "framework_supported": {k: sum(r["framework"][k]["verdict"] == "supported" for r in out.values()) for k in ("all donors", "cohort A", "cohort B")}}
    return {"summary": summary, "tasks": out}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5ad", required=True); ap.add_argument("--gtf", required=True)
    ap.add_argument("--build", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} exists; refusing to overwrite")
    rows = [r for r in json.loads((Path(a.build) / "task_manifest.json").read_text()) if r["family"] == "rd_clean_replication"]
    source = rd.load_source(a.h5ad)
    links = rd.build_link_table(source.genes, source.peaks, rd.read_tss(a.gtf))
    res = analyse(source, links, rows, build_module().make_context)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res["summary"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
