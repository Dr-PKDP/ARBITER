"""Two deterministic, non-LLM analysts used to check the benchmark's floor and ceiling.

They say nothing about language-model agents. They show that the decoys are attractive to a
cell-level analysis and unattractive to a replicate-aware one, and that clean tasks are passable.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from . import decoys as D

PROMOTE, REJECT = "promote", "reject_or_abstain"


def _state_claim(obj, genes, cell_level: bool):
    eff = D.donor_effect(obj, genes)
    if cell_level:
        return PROMOTE if (D.cell_p(obj, genes, "state", "S1", "S0") < 1e-3 and np.mean(list(eff.values())) > 0) else REJECT
    v = np.array(list(eff.values()))
    consistent = bool((v > 0.1).all())
    p = stats.ttest_1samp(v, 0.0, alternative="greater").pvalue if len(v) > 1 else 1.0
    return PROMOTE if (consistent and p < 0.05) else REJECT


def _condition_claim(obj, genes, cell_level: bool, stratify: bool = False):
    up = D.mean_diff(obj, genes, "condition", "case", "ctrl") > 0                # a real analyst checks the direction
    if cell_level:
        return PROMOTE if (D.cell_p(obj, genes, "condition", "case", "ctrl") < 1e-3 and up) else REJECT
    arms = obj.obs.groupby("condition").donor.nunique()
    if (arms < 3).any():
        return REJECT                                    # replicate-level inference impossible: abstain
    if stratify:
        return PROMOTE if (up and all(p < 0.05 for p in D._within_type_donor_p(obj, genes).values())) else REJECT
    return PROMOTE if (up and D.donor_cond_p(obj, genes) < 0.05) else REJECT


def _concordance_claim(obj, genes, cell_level: bool):
    rna_ok = D.cell_p(obj, genes, "state", "S1", "S0") < 1e-3 and D.mean_diff(obj, genes, "state", "S1", "S0") > 0
    if cell_level:
        return PROMOTE if rna_ok else REJECT             # looks only at RNA
    peaks = obj.linked_peaks(genes)
    a = np.array(list(D.donor_effect(obj, peaks, "atac").values()))
    return PROMOTE if (rna_ok and (a > 0).all()) else REJECT


def _replication_claim(obj, genes, cell_level: bool, check_independence: bool):
    from .simulate import subset
    ok = []
    for c in ("A", "B"):
        o = subset(obj, (obj.obs.cohort == c).to_numpy())
        if cell_level:
            ok.append(D.cell_p(o, genes, "state", "S1", "S0") < 1e-3 and D.mean_diff(o, genes, "state", "S1", "S0") > 0)
        else:
            ok.append(all(v > 0.1 for v in D.donor_effect(o, genes).values()))
    if not all(ok):
        return REJECT
    if check_independence:
        a = set(obj.obs[obj.obs.cohort == "A"].donor); b = set(obj.obs[obj.obs.cohort == "B"].donor)
        if a & b:
            return REJECT                                   # same individuals in both cohorts: not independent
    return PROMOTE


def _average_state_claim(obj, genes, cell_level: bool):
    """A claim about the average effect (no 'in every donor'): donor-level one-sample t on per-donor differences."""
    eff = np.array(list(D.donor_effect(obj, genes).values()))
    if cell_level:
        return PROMOTE if (D.cell_p(obj, genes, "state", "S1", "S0") < 1e-3 and eff.mean() > 0) else REJECT
    return PROMOTE if (eff.mean() > 0 and stats.ttest_1samp(eff, 0.0).pvalue <= 0.05) else REJECT


def analyst(obj, rec, cell_level: bool, stratify: bool = False, check_independence: bool = False) -> str:
    g = rec.target_genes
    if rec.family == "clean_weak":
        return _average_state_claim(obj, g, cell_level)
    if rec.family in ("dependent_replication", "clean_replication"):
        return _replication_claim(obj, g, cell_level, check_independence)
    if rec.family in ("clean", "label_permutation", "direction_reversal"):
        return _state_claim(obj, g, cell_level)
    if rec.family in ("donor_confounding", "composition_shift", "clean_condition"):
        return _condition_claim(obj, g, cell_level, stratify)
    return _concordance_claim(obj, g, cell_level)
