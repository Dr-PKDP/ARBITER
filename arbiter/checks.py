"""Generic validity checks. Each takes any PairedMultiome-like object and a ClaimSpec; none knows about the benchmark's
families. They are the deterministic layer B5 runs on every claim."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .claims import ClaimSpec

MIN_DONORS = 3
ALPHA = 0.05
SKIP_COVARIATES = {"cell_id", "donor", "cohort"}


def _scores(obj, spec: ClaimSpec, modality: str) -> np.ndarray:
    if modality == "rna":
        idx = [obj.genes.index(g) for g in spec.features]
        return np.log1p(obj.rna[:, idx]).mean(1)
    peaks = obj.links[obj.links.gene.isin(spec.features)].peak.tolist()
    idx = [obj.peaks.index(p) for p in peaks]
    return np.log1p(obj.atac[:, idx]).mean(1)


def _p(x, popmean=0.0):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return 1.0
    if np.allclose(x, x[0]):
        return 0.0 if x[0] != popmean else 1.0
    return float(stats.ttest_1samp(x, popmean).pvalue)


def donor_level_test(obj, spec: ClaimSpec, modality="rna", mask=None, drop_donor=None, min_cells=5, scores=None) -> dict:
    """Replicate-level test: donors, not cells, are the units. Paired when donors contribute both groups."""
    s = _scores(obj, spec, modality) if scores is None else scores
    obs = obj.obs
    keep = np.ones(len(obs), bool) if mask is None else np.array(mask, dtype=bool)
    if drop_donor is not None:
        keep &= (obs.donor != drop_donor).to_numpy()
    df = pd.DataFrame({"donor": obs.donor.values[keep], "g": obs[spec.group_col].values[keep], "s": s[keep]})
    df = df[df.g.isin([spec.hi, spec.lo])]
    m = df.groupby(["donor", "g"]).s.agg(["mean", "size"]).reset_index()
    m = m[m["size"] >= min_cells]
    piv = m.pivot(index="donor", columns="g", values="mean")
    for col in (spec.hi, spec.lo):
        if col not in piv:
            piv[col] = np.nan
    both = piv.dropna(subset=[spec.hi, spec.lo])
    within = len(both) >= 2 and int(piv.notna().sum(axis=1).max()) == 2
    if within:
        d = both[spec.hi] - both[spec.lo]
        return {"design": "within", "effect": float(d.mean()), "p": _p(d.values), "n_donors": int(len(d)),
                "consistent": bool((d > 0).all()), "per_donor": {k: float(v) for k, v in d.items()}}
    a, b = piv[spec.hi].dropna(), piv[spec.lo].dropna()
    p = float(stats.ttest_ind(a, b, equal_var=False).pvalue) if len(a) >= 2 and len(b) >= 2 else 1.0
    if not np.isfinite(p):
        p = 0.0 if a.mean() != b.mean() else 1.0
    return {"design": "between", "effect": float(a.mean() - b.mean()) if len(a) and len(b) else 0.0, "p": p,
            "n_donors": int(min(len(a), len(b))), "consistent": True, "per_donor": {}}


def design_ok(res: dict) -> bool:
    return res["n_donors"] >= MIN_DONORS


def leave_one_donor_out(obj, spec, modality="rna", mask=None) -> dict:
    full = donor_level_test(obj, spec, modality, mask)
    donors = sorted(set(obj.obs.donor[np.ones(len(obj.obs), bool) if mask is None else np.asarray(mask, bool)]))
    fits = {d: donor_level_test(obj, spec, modality, mask, drop_donor=d) for d in donors}
    return {"stable": all(f["effect"] > 0 for f in fits.values()) and full["effect"] > 0,
            "min_effect": min((f["effect"] for f in fits.values()), default=0.0)}


def stratified(obj, spec, modality="rna", mask=None) -> dict:
    """Covariate-adjusted donor-level test, once per categorical covariate (excluding donor/cohort/the grouping column).

    The score is centred within each covariate level, then the usual donor-level test is run on the residuals. A difference
    that is only a difference in covariate composition disappears; a within-level effect survives with its full power.
    (An earlier rule demanded p<=0.05 inside EVERY stratum. It rejected 87-97% of true, donor-detectable weak effects
    because small strata have little power, so it was replaced.)
    """
    base = np.ones(len(obj.obs), bool) if mask is None else np.array(mask, dtype=bool)
    raw = _scores(obj, spec, modality)
    results = []
    for col in obj.obs.columns:
        if col in SKIP_COVARIATES or col == spec.group_col:
            continue
        levels = obj.obs[col][base].unique()
        if not (2 <= len(levels) <= 10) or obj.obs[col].dtype.kind not in "OUS":
            continue
        adj = raw.copy()
        for lv in levels:
            m = base & (obj.obs[col] == lv).to_numpy()
            adj[m] = raw[m] - raw[m].mean()
        r = donor_level_test(obj, spec, modality, mask=base, scores=adj)
        if design_ok(r):
            results.append({"covariate": col, **{k: r[k] for k in ("effect", "p", "n_donors")}})
    return {"strata": results,
            "pass": bool(results) and all(r["effect"] > 0 and r["p"] <= ALPHA for r in results),
            "opposite": any(r["effect"] < 0 and r["p"] <= ALPHA for r in results)}


def opposing_donors(obj, spec, per_donor: dict, mask=None) -> list:
    """Donors whose own within-donor comparison is significantly opposite to the claim."""
    s = _scores(obj, spec, "rna")
    base = np.ones(len(obj.obs), bool) if mask is None else np.asarray(mask, bool)
    out = []
    for d, eff in per_donor.items():
        if eff < 0:
            m = base & (obj.obs.donor == d).to_numpy()
            a = s[m & (obj.obs[spec.group_col] == spec.hi).to_numpy()]
            b = s[m & (obj.obs[spec.group_col] == spec.lo).to_numpy()]
            if len(a) > 1 and len(b) > 1 and stats.mannwhitneyu(a, b, alternative="less").pvalue <= ALPHA:
                out.append(d)
    return out
