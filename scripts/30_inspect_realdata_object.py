#!/usr/bin/env python3
"""Report the properties of the real multiome object that the Phase 2 pre-specification
has to name. Read-only: it writes one JSON report and changes nothing.

Run on the server, where the object is reachable:

    python scripts/30_inspect_realdata_object.py \
        --h5ad /srv/arbiter_root/arbiter_realdata/GSE194122_multiome.h5ad \
        --out  results/realdata/object_report.json

The report answers five questions the pre-specification cannot settle from the
literature: how many donors and sites the multiome arm actually holds, which
annotation columns exist and under what names, whether a donor-independent
continuous ordering is available to define a cell state without circularity,
where the raw counts live, and how peak names are formatted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ORDERING_CANDIDATES = (
    "GEX_pseudotime_order",
    "ATAC_pseudotime_order",
    "pseudotime_order_GEX",
    "pseudotime_order_ATAC",
    "pseudotime",
    "pseudotime_order",
    "dpt_pseudotime",
    "phase",
    "S_score",
    "G2M_score",
)


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def column_summary(series: pd.Series, max_levels: int = 40) -> dict:
    out: dict = {"dtype": str(series.dtype), "n_missing": int(series.isna().sum())}
    if pd.api.types.is_numeric_dtype(series) and series.nunique(dropna=True) > max_levels:
        out["kind"] = "continuous"
        out["min"] = float(np.nanmin(series.to_numpy(dtype=float)))
        out["max"] = float(np.nanmax(series.to_numpy(dtype=float)))
        out["n_unique"] = int(series.nunique(dropna=True))
    else:
        levels = series.astype(str).value_counts()
        out["kind"] = "categorical"
        out["n_levels"] = int(levels.size)
        out["levels"] = (
            {str(k): int(v) for k, v in levels.items()}
            if levels.size <= max_levels
            else {"truncated_to": max_levels, **{str(k): int(v) for k, v in levels.head(max_levels).items()}}
        )
        out["eligible_for_centring_check"] = bool(2 <= levels.size <= 10)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5ad", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--donor-col", default=None, help="override donor column name")
    parser.add_argument("--site-col", default=None, help="override site column name")
    parser.add_argument("--celltype-col", default=None, help="override cell type column")
    args = parser.parse_args()

    import anndata

    path = Path(args.h5ad)
    adata = anndata.read_h5ad(path, backed="r")

    report: dict = {
        "file": str(path),
        "file_bytes": path.stat().st_size,
        "file_sha256": sha256(path),
        "n_cells": int(adata.n_obs),
        "n_features": int(adata.n_vars),
        "obs_columns": list(map(str, adata.obs.columns)),
        "var_columns": list(map(str, adata.var.columns)),
        # anndata lists X itself under a None key; report only named layers.
        "layers": sorted(str(k) for k in adata.layers.keys() if k is not None),
        "obsm": list(map(str, adata.obsm.keys())),
        "X_dtype": str(adata.X.dtype) if adata.X is not None else None,
    }

    obs = adata.obs.copy()
    report["obs_summary"] = {
        str(col): column_summary(obs[col]) for col in obs.columns
    }

    # Which columns could define a cell state without reusing the tested genes.
    report["ordering_candidates_present"] = [
        c for c in ORDERING_CANDIDATES if c in obs.columns
        and pd.api.types.is_numeric_dtype(obs[c])
    ]
    report["ordering_candidates_present"] += [
        c for c in obs.columns
        if "pseudotime" in str(c).lower() and pd.api.types.is_numeric_dtype(obs[c])
        and c not in report["ordering_candidates_present"]
    ]

    # Modality split and feature naming.
    for col in ("feature_types", "modality", "feature_type"):
        if col in adata.var.columns:
            counts = adata.var[col].astype(str).value_counts()
            report["modality_column"] = col
            report["modality_levels"] = {str(k): int(v) for k, v in counts.items()}
            break
    report["first_feature_names"] = list(map(str, adata.var_names[:5]))
    report["last_feature_names"] = list(map(str, adata.var_names[-5:]))

    # Donor and site structure, which the literature reports inconsistently.
    donor_col = args.donor_col or next(
        (c for c in ("DonorID", "donor", "donor_id", "Donor") if c in obs.columns), None
    )
    site_col = args.site_col or next(
        (c for c in ("Site", "site", "center") if c in obs.columns), None
    )
    ct_col = args.celltype_col or next(
        (c for c in ("cell_type", "celltype", "annotation") if c in obs.columns), None
    )
    report["resolved"] = {"donor": donor_col, "site": site_col, "cell_type": ct_col}

    if donor_col and site_col:
        table = (
            obs.groupby([donor_col, site_col], observed=True)
            .size()
            .unstack(fill_value=0)
        )
        report["donor_by_site_cells"] = {
            str(d): {str(s): int(v) for s, v in row.items() if v > 0}
            for d, row in table.iterrows()
        }
        per_donor_sites = (table > 0).sum(axis=1)
        report["n_donors"] = int(table.shape[0])
        report["n_sites"] = int(table.shape[1])
        report["donors_at_several_sites"] = sorted(
            str(d) for d in per_donor_sites.index[per_donor_sites > 1]
        )
        report["donors_at_one_site"] = sorted(
            str(d) for d in per_donor_sites.index[per_donor_sites == 1]
        )

    if donor_col and ct_col:
        counts = obs.groupby([ct_col, donor_col], observed=True).size()
        enough = counts[counts >= 50].reset_index(name="n")
        per_type = enough.groupby(ct_col, observed=True)[donor_col].nunique()
        report["cell_types_with_50_cells_in_n_donors"] = {
            str(k): int(v) for k, v in per_type.sort_values(ascending=False).items()
        }
        report["cell_types_eligible_at_9_donors"] = sorted(
            str(k) for k, v in per_type.items() if v >= 9
        )

    # Coverage of each ordering column: where it is defined, and in how many donors.
    if donor_col and ct_col:
        coverage = {}
        for col in report["ordering_candidates_present"]:
            have = obs[col].notna()
            frame = obs.loc[have, [ct_col, donor_col]]
            sizes = frame.groupby([ct_col, donor_col], observed=True).size()
            enough = sizes[sizes >= 50].reset_index(name="n")
            donors_per_type = enough.groupby(ct_col, observed=True)[donor_col].nunique()
            coverage[str(col)] = {
                "n_cells_defined": int(have.sum()),
                "cells_defined_by_cell_type": {
                    str(k): int(v)
                    for k, v in frame.groupby(ct_col, observed=True).size().items()
                    if v > 0
                },
                "donors_with_50_defined_cells_by_cell_type": {
                    str(k): int(v) for k, v in donors_per_type.items()
                },
            }
        report["ordering_coverage"] = coverage

    # Chromosome naming of the accessibility features, which has to match the GTF.
    atac_names = (
        adata.var_names[adata.var[report["modality_column"]].astype(str).to_numpy() == "ATAC"]
        if "modality_column" in report
        else adata.var_names
    )
    chroms = pd.Series([str(n).rsplit("-", 2)[0] for n in atac_names]).value_counts()
    report["peak_chromosomes"] = {str(k): int(v) for k, v in chroms.items()}
    report["peak_name_examples"] = list(map(str, atac_names[:3]))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True))
    print(f"wrote {out}")
    for key in (
        "n_cells",
        "n_donors",
        "n_sites",
        "donors_at_several_sites",
        "ordering_candidates_present",
        "layers",
        "modality_levels",
        "cell_types_eligible_at_9_donors",
        "peak_name_examples",
    ):
        if key in report:
            print(f"{key}: {report[key]}")


if __name__ == "__main__":
    main()
