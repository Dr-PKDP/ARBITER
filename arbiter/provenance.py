"""Post-freeze extension (not part of the frozen check library): label-circularity check. EVALUATED AND NOT ADOPTED: the rule flags
independent-state controls and true labels with a real effect as often as circular labels.

A cell-level grouping label (state, cell type) that was obtained by clustering on the tested genes is a deterministic function of the
tested program, so a test of that program across the labels is circular. The check measures how well the donor-centred program score
alone separates the two groups (area under the ROC curve, max(AUC, 1-AUC)). Labels that are a threshold of the tested score give 1.0;
labels that carry the program only through a real, noisy effect give less. Rule fixed before evaluation: circular if AUC >= 0.99.
Scope: detects labels that are a threshold of the tested-gene program score; it does not cover clustering on a different summary of the genes.
Not applicable when the grouping column is constant within donor (e.g. condition)."""
from __future__ import annotations

import numpy as np
from scipy import stats

from .checks import _scores

THRESHOLD = 0.99


def circularity(obj, spec, threshold: float = THRESHOLD) -> dict:
    obs = obj.obs
    g = obs[spec.group_col]
    if (obs.groupby("donor")[spec.group_col].nunique() <= 1).all():
        return {"applicable": False, "auc": None, "circular": False}
    keep = g.isin([spec.hi, spec.lo]).to_numpy()
    tab = obs.assign(s=_scores(obj, spec, "rna")).loc[keep]
    s = (tab.s - tab.groupby("donor").s.transform("mean")).to_numpy()
    y = (g.to_numpy()[keep] == spec.hi)
    r = stats.rankdata(s)
    n1, n0 = int(y.sum()), int((~y).sum())
    auc = (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    auc = float(max(auc, 1 - auc))
    return {"applicable": True, "auc": auc, "circular": bool(auc >= threshold)}


def cap_verdict(verdict: str, obj, spec) -> str:
    """Framework-style cap: a 'supported' verdict becomes 'inconclusive' when the labels are circular."""
    return "inconclusive" if verdict == "supported" and circularity(obj, spec)["circular"] else verdict
