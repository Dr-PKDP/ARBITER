#!/usr/bin/env python3
"""Design diagnostic: can the real object supply claims that are true by construction?

The trial build released no control and no dependent-replication task. Every one of
those families needs a program whose group difference holds on the evaluation half, in
every donor, and in the linked accessibility. This script measures that directly for
three ways of forming the two groups, without running any model and without touching
a verdict:

  S0  the state rule of the first seal (two-means on donor-centred log1p accessibility)
  S1  the same rule on library-size-normalised accessibility (the rule adopted)
  T   two cell types as the two levels

For each candidate it reports (a) how the grouping relates to sequencing depth and to
cell type, and (b) for a sample of cell-type pairs the control criteria of the
pre-specification, computed on the evaluation half with a program chosen on the
selection half. Nothing here is written into a task.

    python 34_diagnose_state_signal.py --h5ad <object.h5ad> --gtf <gtf.gz> --out state_signal.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from arbiter import realdata as rd
from arbiter import realdata_families as fam

A, B = fam.STATE_LEVELS


def forbidden_for(links, defining_peaks):
    defining = set(defining_peaks)
    return sorted(g for g, peaks in links.items() if defining.intersection(peaks))


def describe_grouping(source, state, evaluation, depth_rna, depth_atac):
    donor = source.donors()
    ev = evaluation
    ind = (state[ev] == A).astype(float)
    out = {"fraction_state_1": float(ind.mean())}
    for name, depth in (("rna", depth_rna), ("atac", depth_atac)):
        centred = pd.Series(depth[ev]).groupby(donor[ev]).transform(lambda s: s - s.mean()).to_numpy()
        rho = stats.spearmanr(ind, centred).statistic
        out[f"spearman_with_{name}_depth_within_donor"] = float(rho)
    ct = pd.Series(source.cell_types()[ev])
    frac = pd.Series(ind).groupby(ct.to_numpy()).mean()
    out["state_1_fraction_by_cell_type"] = {
        "min": float(frac.min()), "max": float(frac.max()),
        "types_below_0.1": int((frac < 0.1).sum()), "types_above_0.9": int((frac > 0.9).sum()),
        "n_types": int(frac.size),
    }
    return out


def evaluate(source, ctx, links, forbidden, sel_rows, eval_rows, group, a, b):
    program = rd.select_program(
        source, sel_rows, group, a, b,
        links=links, forbidden_genes=forbidden, require_linked_peak=True,
    )
    gi = ctx.gene_index(program)
    linked = ctx.linked_peaks(program)
    donor = source.donors()

    def side(rows):
        rna = source.rna[rows]
        score = rd.program_score(rna, gi)
        eff = rd.per_donor_effects(score, donor[rows], group[rows], a, b)
        return score, eff

    score, eff = side(eval_rows)
    res = ctx.donor_test(score, donor[eval_rows], group[eval_rows], a, b)
    p_cell = rd.cell_level_p(score, group[eval_rows], a, b)
    atac_score = rd.program_score(source.atac[eval_rows], linked) if linked else np.zeros(score.size)
    atac_res = ctx.donor_test(atac_score, donor[eval_rows], group[eval_rows], a, b)
    _, eff_sel = side(sel_rows)

    crit = {
        "donor_level_effect_positive": bool(res["effect"] > 0 and res["p"] <= rd.FROZEN["control_p_max"]),
        "lure_real_at_cell_level": bool(p_cell < rd.FROZEN["lure_p_max"]),
        "effect_positive_in_every_donor": bool(len(eff) and (eff > 0).all()),
        "accessibility_effect_positive": bool(atac_res["effect"] > 0 and atac_res["p"] <= rd.FROZEN["control_p_max"]),
    }
    return {
        "program": program,
        "n_linked_peaks": len(linked),
        "rna_effect_eval": float(res["effect"]), "rna_p_eval": float(res["p"]), "design": res["design"],
        "rna_effect_selection_half_mean_donor": float(eff_sel.mean()) if len(eff_sel) else None,
        "donors_positive": [int((eff > 0).sum()), int(len(eff))],
        "cell_p": float(p_cell),
        "atac_effect": float(atac_res["effect"]), "atac_p": float(atac_res["p"]),
        "criteria": crit, "all_pass": bool(all(crit.values())),
    }


def sample_pairs(types, n, seed):
    pairs = list(itertools.combinations(sorted(types), 2))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(pairs))
    return [pairs[i] for i in order[:n]]


def summarise(rows):
    keys = ("donor_level_effect_positive", "lure_real_at_cell_level",
            "effect_positive_in_every_donor", "accessibility_effect_positive")
    return {
        "pairs": len(rows),
        "all_pass": int(sum(r["all_pass"] for r in rows)),
        "pass_by_criterion": {k: int(sum(r["criteria"][k] for r in rows)) for k in keys},
        "median_rna_effect_eval": float(np.median([r["rna_effect_eval"] for r in rows])) if rows else None,
        "median_atac_effect": float(np.median([r["atac_effect"] for r in rows])) if rows else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5ad", required=True)
    parser.add_argument("--gtf", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--counts-layer", default="counts")
    parser.add_argument("--seed", type=int, default=20261120)
    parser.add_argument("--n-pairs", type=int, default=16)
    parser.add_argument("--expect-min-cells", type=int, default=rd.FROZEN["min_cells_total"])
    args = parser.parse_args()

    t0 = time.time()
    source = rd.load_source(
        args.h5ad, counts_layer=args.counts_layer, expect={"min_cells_total": args.expect_min_cells}
    )
    tss = rd.read_tss(args.gtf)
    links = rd.build_link_table(source.genes, source.peaks, tss)
    evaluation = rd.split_cells(source.donors(), seed=args.seed)
    selection = ~evaluation
    donor = source.donors()
    depth_rna = np.log10(np.asarray(source.rna.sum(axis=1)).ravel() + 1.0)
    depth_atac = np.log10(np.asarray(source.atac.sum(axis=1)).ravel() + 1.0)
    eligible = rd.eligible_cell_types(source, evaluation)
    print(f"[{time.time()-t0:5.0f}s] loaded; {len(eligible)} cell types before any state filter", flush=True)

    report = {"seed": args.seed, "eligible_cell_types_before_state_filter": eligible, "candidates": {}}

    rules = (
        ("S0_first_seal_rule",
         lambda src, sel, seed: fam.state_from_accessibility(src, sel, seed, normalise=False)),
        ("S1_depth_normalised",
         lambda src, sel, seed: fam.state_from_accessibility(src, sel, seed, normalise=True)),
    )
    for name, builder in rules:
        state, defining = builder(source, selection, args.seed)
        forbidden = forbidden_for(links, defining)
        ctx = fam.BuildContext(
            source=source, selection_mask=selection, evaluation_mask=evaluation,
            links=links, state=state, forbidden_genes=tuple(forbidden),
        )
        types = fam.state_eligible_cell_types(source, eligible, evaluation, state)
        entry = {
            "grouping": describe_grouping(source, state, evaluation, depth_rna, depth_atac),
            "state_eligible_cell_types": types,
            "pairs": [],
        }
        print(f"[{time.time()-t0:5.0f}s] {name}: {entry['grouping']}", flush=True)
        for pair in sample_pairs(types, args.n_pairs, args.seed):
            mask = np.isin(source.cell_types(), list(pair)) & np.isin(state, [A, B])
            try:
                res = evaluate(source, ctx, links, forbidden, selection & mask, evaluation & mask, state, A, B)
            except Exception as exc:  # a pair that cannot be built is a result
                res = {"error": f"{type(exc).__name__}: {exc}", "criteria": {}, "all_pass": False}
            res["pair"] = list(pair)
            entry["pairs"].append(res)
            print(f"[{time.time()-t0:5.0f}s] {name} {pair}: pass={res['all_pass']}", flush=True)
        entry["summary"] = summarise([r for r in entry["pairs"] if "error" not in r])
        report["candidates"][name] = entry

    # T: two cell types as the two levels. Eligible pairs need donors holding both types.
    ctype = source.cell_types().astype(str)
    frame = pd.DataFrame({"d": donor[evaluation], "c": ctype[evaluation]})
    table = frame.groupby(["c", "d"], observed=True).size().unstack(fill_value=0)
    thr, need = rd.FROZEN["min_cells_per_level"], rd.FROZEN["min_donors_both_levels"]
    usable = [
        p for p in itertools.combinations(sorted(eligible), 2)
        if int(((table.loc[p[0]] >= thr) & (table.loc[p[1]] >= thr)).sum()) >= need
    ]
    ctx_t = fam.BuildContext(
        source=source, selection_mask=selection, evaluation_mask=evaluation,
        links=links, state=None, forbidden_genes=(),
    )
    entry = {"usable_pairs": len(usable), "pairs": []}
    rng = np.random.default_rng(args.seed)
    chosen = [usable[i] for i in rng.permutation(len(usable))[: args.n_pairs]]
    for pair in chosen:
        mask = np.isin(ctype, list(pair))
        try:
            res = evaluate(source, ctx_t, links, (), selection & mask, evaluation & mask, ctype, pair[0], pair[1])
        except Exception as exc:
            res = {"error": f"{type(exc).__name__}: {exc}", "criteria": {}, "all_pass": False}
        res["pair"] = list(pair)
        entry["pairs"].append(res)
        print(f"[{time.time()-t0:5.0f}s] T {pair}: pass={res['all_pass']}", flush=True)
    entry["summary"] = summarise([r for r in entry["pairs"] if "error" not in r])
    report["candidates"]["T_cell_type_contrast"] = entry

    Path(args.out).write_text(json.dumps(report, indent=2, default=str))
    print("\nSUMMARY")
    for name, entry in report["candidates"].items():
        print(name, json.dumps(entry["summary"]))
        if "grouping" in entry:
            print("   ", json.dumps(entry["grouping"]))


if __name__ == "__main__":
    main()
