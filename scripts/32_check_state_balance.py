#!/usr/bin/env python3
"""Design diagnostic for state rule 2 (library-size-normalised accessibility, as adopted
in the second revision of the pre-specification). Uses accessibility and cell metadata only; no
expression value is read into any statistic, so no outcome of any family is seen.

For three declared seeds it derives the rule-2 state and reports, for every eligible
cell type, how many donors have at least 50 evaluation-half cells at each level.
A cell type is usable by the families only if the state is present in both levels
across enough donors, so this is the check that decides whether rule 2 can support
the eight tasks per family before the pre-specification is sealed.

    python scripts/32_check_state_balance.py --h5ad <object.h5ad> --out state_balance.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from arbiter import realdata as rd
from arbiter import realdata_families as fam


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5ad", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--counts-layer", default="counts")
    parser.add_argument("--seed", type=int, default=20261120)
    parser.add_argument("--expect-min-cells", type=int, default=rd.FROZEN["min_cells_total"])
    args = parser.parse_args()

    source = rd.load_source(
        args.h5ad,
        counts_layer=args.counts_layer,
        expect={"min_cells_total": args.expect_min_cells},
    )
    donor, cell_type = source.donors(), source.cell_types()
    thr = rd.FROZEN["min_cells_per_level"]

    counts = (
        pd.DataFrame({"d": donor, "c": cell_type}).groupby(["c", "d"], observed=True).size()
    )
    per_type = counts[counts >= thr].reset_index().groupby("c", observed=True)["d"].nunique()
    eligible = sorted(str(k) for k, v in per_type.items() if v >= rd.FROZEN["min_donors_for_celltype"])

    report = {"eligible_cell_types": eligible, "seeds": {}}
    for offset in range(3):
        seed = args.seed + offset
        evaluation = rd.split_cells(donor, seed)
        selection = ~evaluation
        state, peaks = fam.state_from_accessibility(source, selection, seed)
        frame = pd.DataFrame({"d": donor, "c": cell_type, "s": state, "e": evaluation})
        frame = frame[frame["e"]]
        out = {"fraction_late_overall": float((state == fam.STATE_LEVELS[0]).mean())}
        for ct in eligible:
            sub = frame[frame["c"] == ct]
            table = sub.groupby(["d", "s"], observed=True).size().unstack(fill_value=0)
            for level in fam.STATE_LEVELS:
                if level not in table:
                    table[level] = 0
            both = int(((table[fam.STATE_LEVELS[0]] >= thr) & (table[fam.STATE_LEVELS[1]] >= thr)).sum())
            out[ct] = {
                "donors_with_both_levels_at_50": both,
                "fraction_late": float((sub["s"] == fam.STATE_LEVELS[0]).mean()),
                "n_evaluation_cells": int(len(sub)),
            }
        report["seeds"][str(seed)] = out

    path = Path(args.out)
    path.write_text(json.dumps(report, indent=2, sort_keys=True))
    print(f"wrote {path}")
    for seed, out in report["seeds"].items():
        print(f"seed {seed}: overall late fraction {out['fraction_late_overall']:.2f}")
        for ct in eligible:
            row = out[ct]
            print(f"  {ct:22s} donors with both levels: {row['donors_with_both_levels_at_50']:2d}"
                  f"  late fraction {row['fraction_late']:.2f}")


if __name__ == "__main__":
    main()
