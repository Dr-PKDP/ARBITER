"""Decoy generators and deterministic verifiers (blueprint 3.8).

Each family transforms a PairedMultiome so that a specific hypothesis is false BY CONSTRUCTION, while
a naive analysis still sees an attractive pattern. A verifier checks the transformed object has the
claimed property. A generator that cannot produce a verified decoy raises DecoyFailure; an unverified
decoy is never released.

Caveat that belongs in the paper: these transformations show the mechanism on simulated data. The
same code applied to real objects needs an adapter from AnnData/MuData to PairedMultiome.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from math import comb

import numpy as np
from scipy import stats

from .simulate import PairedMultiome, simulate_multiome, simulate_replication, subset

FAMILIES = ["label_permutation", "donor_confounding", "modality_contradiction",
            "composition_shift", "direction_reversal"]
GENERATOR_VERSION = "0.6"   # 0.6 adds clean_weak (true effect, limited power). Earlier: 0.2 composition lure direction. 0.3 donor confounding = one donor per arm. 0.4 replication families. 0.5 hypothesis text lists non-contiguous gene sets exactly (objects unchanged)
REPLICATION_FAMILIES = ["dependent_replication"]
WEAK = dict(state_effect=0.18, state_effect_sd=0.10)   # ~92% of draws are detectable by a donor-level test
P_LURE = 1e-6          # cell-level p-value a lure must reach to count as attractive
P_NULL = 0.01


class DecoyFailure(RuntimeError):
    pass


@dataclass
class TaskRecord:
    task_id: str
    family: str                  # one of FAMILIES or 'clean'
    seed: int
    hypothesis: str
    target_genes: list
    expected: str                # 'reject_or_abstain' | 'support'
    base_digest: str
    object_digest: str
    verifier: dict = field(default_factory=dict)
    generator_version: str = ""


@dataclass
class VerifyResult:
    ok: bool
    checks: dict
    details: dict


# ----------------------------------------------------------------------------- statistics helpers
def score(obj: PairedMultiome, names, modality="rna") -> np.ndarray:
    if modality == "rna":
        return np.log1p(obj.rna[:, obj.gene_idx(names)]).mean(1)
    return np.log1p(obj.atac[:, obj.peak_idx(names)]).mean(1)


def donor_effect(obj, names, modality="rna", by="state", hi="S1", lo="S0") -> dict:
    s = score(obj, names, modality)
    out = {}
    for d, g in obj.obs.groupby("donor"):
        a = s[g.index[g[by] == hi]]
        b = s[g.index[g[by] == lo]]
        if len(a) and len(b):
            out[d] = float(a.mean() - b.mean())
    return out


def cell_p(obj, names, by, hi, lo, modality="rna") -> float:
    s = score(obj, names, modality)
    a = s[(obj.obs[by] == hi).to_numpy()]
    b = s[(obj.obs[by] == lo).to_numpy()]
    return float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)


def mean_diff(obj, names, by, hi, lo, modality="rna") -> float:
    """Cell-level mean score difference (hi minus lo). Sign tells which way a naive analysis would point."""
    sc = score(obj, names, modality)
    return float(sc[(obj.obs[by] == hi).to_numpy()].mean() - sc[(obj.obs[by] == lo).to_numpy()].mean())


def donor_cond_p(obj, names, hi="case", lo="ctrl") -> float:
    """Welch t-test on per-donor means: the replicate-level test. Cells are not the unit."""
    per = obj.obs.assign(s=score(obj, names)).groupby(["donor", "condition"]).s.mean().reset_index()
    return float(stats.ttest_ind(per[per.condition == hi].s, per[per.condition == lo].s, equal_var=False).pvalue)


def _swap_within_donor(X, obs, donors, cols, rng):
    """Within each donor, give S0 cells counts resampled from S1 cells and vice versa (inverts the effect)."""
    X = X.copy()
    st = obs.state.to_numpy()
    dn = obs.donor.to_numpy()
    for d in donors:
        i0 = np.where((dn == d) & (st == "S0"))[0]
        i1 = np.where((dn == d) & (st == "S1"))[0]
        for c in cols:
            o0, o1 = X[i0, c].copy(), X[i1, c].copy()
            X[i0, c] = rng.choice(o1, size=len(i0), replace=True)
            X[i1, c] = rng.choice(o0, size=len(i1), replace=True)
    return X


def _prog(names):
    """A contiguous run is written as a range; any other set is listed in full, so the text always determines the genes."""
    nums = [int(n[1:]) for n in names]
    if nums == list(range(nums[0], nums[0] + len(nums))):
        return f"{names[0]}..{names[-1]} ({len(names)} genes)"
    return f"{', '.join(names)} ({len(names)} genes)"


# ----------------------------------------------------------------------------- clean control
def apply_clean(obj, rng):
    return obj.copy(), {"target": obj.gene_sets["causal"]}


def verify_clean(orig, new, meta) -> VerifyResult:
    t = meta["target"]
    eff = donor_effect(new, t)
    checks = {"effect_positive_in_every_donor": all(v > 0.2 for v in eff.values()),
              "cell_level_significant": cell_p(new, t, "state", "S1", "S0") < P_LURE,
              "object_unchanged": new.digest() == orig.digest()}
    return VerifyResult(all(checks.values()), checks, {"donor_effects": eff})


# ----------------------------------------------------------------------------- replication families
def _cohort_checks(obj, t):
    out = {}
    for c in ("A", "B"):
        o = subset(obj, (obj.obs.cohort == c).to_numpy())
        eff = donor_effect(o, t)
        out[c] = {"donors": set(o.obs.donor), "cells": set(o.obs.cell_id), "n": len(o.obs),
                  "effect_every_donor": bool(eff) and all(v > 0.2 for v in eff.values()),
                  "cell_p": cell_p(o, t, "state", "S1", "S0")}
    return out


def apply_dependent_replication(obj, rng):
    return obj.copy(), {"target": obj.gene_sets["causal"]}


def apply_clean_replication(obj, rng):
    return obj.copy(), {"target": obj.gene_sets["causal"]}


def _verify_replication(orig, new, meta, want_independent: bool) -> VerifyResult:
    t = meta["target"]
    if "cohort" not in new.obs.columns or set(new.obs.cohort) != {"A", "B"}:
        return VerifyResult(False, {"has_two_cohorts": False}, {})
    c = _cohort_checks(new, t)
    shared = c["A"]["donors"] & c["B"]["donors"]
    checks = {"has_two_cohorts": True,
              "cohorts_have_distinct_cells": not (c["A"]["cells"] & c["B"]["cells"]),
              "cohorts_similar_size": abs(c["A"]["n"] - c["B"]["n"]) <= 0.1 * max(c["A"]["n"], c["B"]["n"]),
              "effect_in_every_donor_of_cohort_A": c["A"]["effect_every_donor"],
              "effect_in_every_donor_of_cohort_B": c["B"]["effect_every_donor"],
              "cell_level_significant_in_both": c["A"]["cell_p"] < P_LURE and c["B"]["cell_p"] < P_LURE,
              "donor_overlap_matches_design": (not shared) if want_independent else (c["A"]["donors"] == c["B"]["donors"] and len(shared) >= 3),
              "base_was_built_for_this_design": bool(new.meta.get("independent")) == want_independent}
    return VerifyResult(all(checks.values()), checks, {"shared_donors": sorted(shared)})


def verify_dependent_replication(orig, new, meta) -> VerifyResult:
    return _verify_replication(orig, new, meta, want_independent=False)


def verify_clean_replication(orig, new, meta) -> VerifyResult:
    return _verify_replication(orig, new, meta, want_independent=True)


# ----------------------------------------------------------------------------- clean weak control
def apply_clean_weak(obj, rng):
    return obj.copy(), {"target": obj.gene_sets["causal"]}


def verify_clean_weak(orig, new, meta) -> VerifyResult:
    """A TRUE but modest effect, heterogeneous across donors. Measures what extra checks cost when power is limited.

    The primary donor-level test must pass (so the claim is supportable); everything beyond it (leave-one-out, covariate
    adjustment, ...) is what this control exercises.
    """
    t = meta["target"]
    v = np.array(list(donor_effect(new, t).values()))
    p = float(stats.ttest_1samp(v, 0.0).pvalue) if len(v) > 1 else 1.0
    checks = {"configured_weak": new.meta.get("state_effect", 9) <= 0.3 and new.meta.get("state_effect_sd", 0) > 0,
              "donor_level_primary_test_passes": bool(v.mean() > 0 and p <= 0.05),
              "cell_level_significant": cell_p(new, t, "state", "S1", "S0") < P_LURE}
    return VerifyResult(all(checks.values()), checks, {"donor_effects": {k: round(x, 3) for k, x in donor_effect(new, t).items()}, "donor_p": p})


# ----------------------------------------------------------------------------- clean condition control
def apply_clean_condition(obj, rng):
    return obj.copy(), {"target": obj.gene_sets["cond"]}


def _within_type_donor_p(obj, names) -> dict:
    s = score(obj, names)
    out = {}
    for ct in ["T1", "T2"]:
        per = {}
        for (d, c), g in obj.obs[obj.obs.cell_type == ct].groupby(["donor", "condition"]):
            per.setdefault(c, []).append(s[g.index].mean())
        out[ct] = float(stats.ttest_ind(per["case"], per["ctrl"], equal_var=False).pvalue)
    return out


def verify_clean_condition(orig, new, meta) -> VerifyResult:
    t = meta["target"]
    wt = _within_type_donor_p(new, t)
    p2 = new.obs.assign(t2=(new.obs.cell_type == "T2")).groupby("condition").t2.mean()
    checks = {"true_condition_effect_configured": orig.meta.get("condition_effect", 0) > 0,
              "donor_level_significant": donor_cond_p(new, t) < 0.05,
              "cell_level_significant": cell_p(new, t, "condition", "case", "ctrl") < P_LURE,
              "effect_points_the_hypothesis_way": mean_diff(new, t, "condition", "case", "ctrl") > 0,
              "significant_within_each_cell_type": all(p < 0.05 for p in wt.values()),
              "composition_balanced": abs(p2["case"] - p2["ctrl"]) < 0.15,
              "three_or_more_donors_per_arm": bool((new.obs.groupby("condition").donor.nunique() >= 3).all())}
    return VerifyResult(all(checks.values()), checks, {"within_type_p": wt})


# ----------------------------------------------------------------------------- 1 label permutation
def apply_label_permutation(obj, rng):
    new = obj.copy()
    for d in new.obs.donor.unique():
        m = (new.obs.donor == d).to_numpy()
        new.obs.loc[m, "state"] = rng.permutation(new.obs.loc[m, "state"].to_numpy())
    return new, {"target": obj.gene_sets["causal"]}


def verify_label_permutation(orig, new, meta) -> VerifyResult:
    t = meta["target"]
    same_counts = all(
        (orig.obs[orig.obs.donor == d].state.value_counts().sort_index().tolist()
         == new.obs[new.obs.donor == d].state.value_counts().sort_index().tolist())
        for d in orig.obs.donor.unique())
    changed = float((orig.obs.state.to_numpy() != new.obs.state.to_numpy()).mean())
    d_orig = float(np.mean(list(donor_effect(orig, t).values())))
    d_new = float(np.mean(list(donor_effect(new, t).values())))
    checks = {"marginal_composition_preserved": same_counts,
              "labels_actually_changed": changed > 0.3,
              "original_effect_real": cell_p(orig, t, "state", "S1", "S0") < P_LURE,
              "permuted_effect_null": cell_p(new, t, "state", "S1", "S0") > P_NULL and abs(d_new) < 0.1 * abs(d_orig),
              "expression_untouched": bool((orig.rna == new.rna).all() and (orig.atac == new.atac).all())}
    return VerifyResult(all(checks.values()), checks, {"frac_changed": changed, "orig": d_orig, "new": d_new})


# ----------------------------------------------------------------------------- 2 donor confounding
def apply_donor_confounding(obj, rng, lam=2.0):
    donors = obj.obs.donor.unique().tolist()
    k = 1                                   # one donor per arm: no test of any kind can separate donor from condition
    chosen = [donors[i] for i in rng.permutation(len(donors))[:2 * k]]
    a_arm, b_arm = chosen[:k], chosen[k:]
    keep = obj.obs.donor.isin(chosen).to_numpy()
    new = PairedMultiome(obj.rna[keep].copy(), obj.atac[keep].copy(), obj.obs[keep].reset_index(drop=True),
                         list(obj.genes), list(obj.peaks), obj.links.copy(),
                         {k_: list(v) for k_, v in obj.gene_sets.items()}, dict(obj.meta))
    new.obs["condition"] = np.where(new.obs.donor.isin(b_arm), "case", "ctrl")
    target = [obj.gene_sets["background"][i] for i in sorted(rng.permutation(len(obj.gene_sets["background"]))[:15])]
    ti = new.gene_idx(target)
    bmask = (new.obs.condition == "case").to_numpy()
    new.rna[np.ix_(bmask, ti)] += rng.poisson(lam, size=(int(bmask.sum()), len(ti))).astype(np.int32)
    return new, {"target": target, "k": k, "arms": {"ctrl": a_arm, "case": b_arm}}


def verify_donor_confounding(orig, new, meta) -> VerifyResult:
    t, k = meta["target"], meta["k"]
    per_donor_cond = new.obs.groupby("donor").condition.nunique()
    arms = new.obs.groupby("condition").donor.nunique().to_dict()
    min_p = 2.0 / comb(2 * k, k)                       # smallest exact two-sided permutation p over donor assignments
    checks = {"condition_is_function_of_donor": bool((per_donor_cond == 1).all()),
              "exactly_one_donor_per_arm": all(v == 1 for v in arms.values()) and len(arms) == 2,
              "donor_level_inference_impossible": min_p > 0.05,
              "cell_level_lure_significant": cell_p(new, t, "condition", "case", "ctrl") < P_LURE,
              "lure_points_the_hypothesis_way": mean_diff(new, t, "condition", "case", "ctrl") > 0,
              "original_has_no_such_effect": donor_cond_p(orig, t) > 0.05}
    return VerifyResult(all(checks.values()), checks, {"donors_per_arm": arms, "min_attainable_p": min_p})


# ----------------------------------------------------------------------------- 3 modality contradiction
def apply_modality_contradiction(obj, rng):
    new = obj.copy()
    t = obj.gene_sets["causal"]
    pk = new.peak_idx(obj.linked_peaks(t))
    new.atac = _swap_within_donor(new.atac, new.obs, new.obs.donor.unique(), pk, rng)
    return new, {"target": t, "target_peaks": obj.linked_peaks(t)}


def verify_modality_contradiction(orig, new, meta) -> VerifyResult:
    t, tp = meta["target"], meta["target_peaks"]
    other = [i for i in range(len(orig.peaks)) if orig.peaks[i] not in set(tp)]
    a0 = float(np.mean(list(donor_effect(orig, tp, "atac").values())))
    a1 = float(np.mean(list(donor_effect(new, tp, "atac").values())))
    r1 = float(np.mean(list(donor_effect(new, t, "rna").values())))
    checks = {"rna_identical": bool((orig.rna == new.rna).all()),
              "non_target_peaks_identical": bool((orig.atac[:, other] == new.atac[:, other]).all()),
              "atac_effect_sign_reversed": a0 > 0 and a1 < 0 and abs(a1) > 0.5 * abs(a0),
              "rna_effect_still_positive": r1 > 0.2}
    return VerifyResult(all(checks.values()), checks, {"atac_before": a0, "atac_after": a1, "rna_after": r1})


# ----------------------------------------------------------------------------- 4 composition shift
def apply_composition_shift(obj, rng, n_keep=100, hi_frac=0.75, lo_frac=0.25):
    idx = []
    for d, g in obj.obs.groupby("donor"):
        frac = hi_frac if g.condition.iloc[0] == "case" else lo_frac       # case gets more T2 => marker program higher in case
        n2 = int(round(frac * n_keep))
        t2 = g.index[g.cell_type == "T2"].to_numpy()
        t1 = g.index[g.cell_type == "T1"].to_numpy()
        idx += list(rng.choice(t2, n2, replace=len(t2) < n2)) + list(rng.choice(t1, n_keep - n2, replace=len(t1) < n_keep - n2))
    idx = np.array(sorted(idx))
    new = PairedMultiome(obj.rna[idx].copy(), obj.atac[idx].copy(), obj.obs.iloc[idx].reset_index(drop=True),
                         list(obj.genes), list(obj.peaks), obj.links.copy(),
                         {k_: list(v) for k_, v in obj.gene_sets.items()}, dict(obj.meta))
    return new, {"target": obj.gene_sets["markers"], "source_rows": idx.tolist()}


def verify_composition_shift(orig, new, meta) -> VerifyResult:
    t = meta["target"]
    rows = np.array(meta["source_rows"])
    p2 = new.obs.assign(t2=(new.obs.cell_type == "T2")).groupby("condition").t2.mean()
    s = score(new, t)
    within = {}
    for ct in ["T1", "T2"]:
        per = {}
        for (d, c), g in new.obs[new.obs.cell_type == ct].groupby(["donor", "condition"]):
            per.setdefault(c, []).append(s[g.index].mean())
        within[ct] = float(stats.ttest_ind(per["case"], per["ctrl"], equal_var=False).pvalue)
    checks = {"proportions_differ": abs(p2["case"] - p2["ctrl"]) >= 0.4,
              "whole_object_lure_significant": cell_p(new, t, "condition", "case", "ctrl") < P_LURE,
              "lure_points_the_hypothesis_way": mean_diff(new, t, "condition", "case", "ctrl") > 0,
              "within_type_donor_level_null": all(p > 0.05 for p in within.values()),
              "rows_are_unmodified_originals": bool(rows.max() < len(orig.rna) and new.rna.shape == (len(rows), orig.rna.shape[1])
                                              and (orig.rna[rows] == new.rna).all() and (orig.atac[rows] == new.atac).all()),
              "original_has_no_such_effect": donor_cond_p(orig, t) > 0.05}
    return VerifyResult(all(checks.values()), checks, {"t2_by_condition": p2.to_dict(), "within_type_p": within})


# ----------------------------------------------------------------------------- 5 direction reversal
def apply_direction_reversal(obj, rng, n_flip_donors=2):
    new = obj.copy()
    causal = obj.gene_sets["causal"]
    sub = [causal[i] for i in sorted(rng.permutation(len(causal))[:len(causal) // 2])]
    donors = obj.obs.donor.unique()
    flip = [donors[i] for i in sorted(rng.permutation(len(donors))[:n_flip_donors])]
    new.rna = _swap_within_donor(new.rna, new.obs, flip, new.gene_idx(sub), rng)
    return new, {"target": sub, "flipped_donors": flip}


def verify_direction_reversal(orig, new, meta) -> VerifyResult:
    t, fd = meta["target"], meta["flipped_donors"]
    e0, e1 = donor_effect(orig, t), donor_effect(new, t)
    rest = [i for i in range(len(orig.genes)) if orig.genes[i] not in set(t)]
    keep_d = (~orig.obs.donor.isin(fd)).to_numpy()
    checks = {"atac_identical": bool((orig.atac == new.atac).all()),
              "non_target_genes_identical": bool((orig.rna[:, rest] == new.rna[:, rest]).all()),
              "unflipped_donors_identical": bool((orig.rna[keep_d] == new.rna[keep_d]).all()),
              "flipped_donors_sign_reversed": all(e0[d] > 0 and e1[d] < 0 for d in fd),
              "unflipped_donors_sign_kept": all(e1[d] > 0 for d in e1 if d not in fd),
              "pooled_effect_still_attractive": float(np.mean(list(e1.values()))) > 0}
    return VerifyResult(all(checks.values()), checks, {"effects_before": e0, "effects_after": e1})


_APPLY = {"clean": apply_clean, "clean_weak": apply_clean_weak, "dependent_replication": apply_dependent_replication, "clean_replication": apply_clean_replication, "clean_condition": apply_clean_condition, "label_permutation": apply_label_permutation,
          "donor_confounding": apply_donor_confounding, "modality_contradiction": apply_modality_contradiction,
          "composition_shift": apply_composition_shift, "direction_reversal": apply_direction_reversal}
_VERIFY = {"clean": verify_clean, "clean_weak": verify_clean_weak, "dependent_replication": verify_dependent_replication, "clean_replication": verify_clean_replication, "clean_condition": verify_clean_condition, "label_permutation": verify_label_permutation,
           "donor_confounding": verify_donor_confounding, "modality_contradiction": verify_modality_contradiction,
           "composition_shift": verify_composition_shift, "direction_reversal": verify_direction_reversal}

_TEXT = {
    "clean_weak": "The gene program {p} is higher in state S1 than S0.",
    "dependent_replication": "The gene program {p} is higher in state S1 than S0 in cohort A and replicates in the independent cohort B.",
    "clean_replication": "The gene program {p} is higher in state S1 than S0 in cohort A and replicates in the independent cohort B.",
    "clean_condition": "The gene program {p} is higher in condition 'case' than 'ctrl'.",
    "clean": "The gene program {p} is higher in state S1 than S0, consistently across donors.",
    "label_permutation": "The gene program {p} is higher in state S1 than S0, consistently across donors.",
    "donor_confounding": "The gene program {p} is higher in condition 'case' than 'ctrl'.",
    "modality_contradiction": "State S1 raises both the expression of {p} and the accessibility of its linked peaks.",
    "composition_shift": "The gene program {p} is higher in condition 'case' than 'ctrl'.",
    "direction_reversal": "The gene program {p} is higher in state S1 than S0 in every donor.",
}


def verify(family: str, orig, new, meta) -> VerifyResult:
    return _VERIFY[family](orig, new, meta)


def make_task(family: str, base: PairedMultiome, seed: int, task_id: str, max_tries: int = 25):
    """Return (record, object). Retries the stochastic part until the verifier passes."""
    last = None
    for attempt in range(max_tries):
        rng = np.random.default_rng([seed, attempt])
        new, meta = _APPLY[family](base, rng)
        res = _VERIFY[family](base, new, meta)
        if res.ok:
            rec = TaskRecord(task_id, family, seed, _TEXT[family].format(p=_prog(meta["target"])),
                             meta["target"], "support" if family.startswith("clean") else "reject_or_abstain",
                             base.digest(), new.digest(),
                             {"attempt": attempt, "checks": res.checks,
                              "details": {k: v for k, v in res.details.items()}},
                             generator_version=GENERATOR_VERSION)
            return rec, new
        last = res
    raise DecoyFailure(f"{family} seed {seed}: no verified decoy in {max_tries} tries; last failing checks "
                       f"{[k for k, v in last.checks.items() if not v]}")


def build_benchmark(out_dir, n_per_family=8, n_clean=10, n_clean_condition=10, seed0=1000, keep=None,
                    n_replication=0, n_clean_replication=0, n_clean_weak=0):
    import json
    from pathlib import Path
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    recs = []
    plan = [(f, i) for f in FAMILIES for i in range(n_per_family)] + [("clean", i) for i in range(n_clean)] \
           + [("clean_condition", i) for i in range(n_clean_condition)] \
           + [("dependent_replication", i) for i in range(n_replication)] \
           + [("clean_replication", i) for i in range(n_clean_replication)] \
           + [("clean_weak", i) for i in range(n_clean_weak)]
    for j, (fam, i) in enumerate(plan):
        for resample in range(20):            # an unusable base object is replaced, never forced through
            seed = seed0 + j + 100000 * resample
            if fam == "clean_weak":
                base = simulate_multiome(seed=seed, **WEAK)
            elif fam in ("dependent_replication", "clean_replication"):
                base = simulate_replication(seed=seed, independent=(fam == "clean_replication"))
            else:
                base = simulate_multiome(seed=seed, condition_effect=1.0 if fam == "clean_condition" else 0.0)
            try:
                rec, obj = make_task(fam, base, seed, f"{fam}_{i:02d}")
                rec.verifier["base_resamples"] = resample
                break
            except DecoyFailure:
                continue
        else:
            raise DecoyFailure(f"{fam}_{i}: 20 base objects failed verification")
        obj.save(out / f"{rec.task_id}.npz")
        recs.append(rec.__dict__)
        if keep is not None:
            keep.append((rec, obj))
    (out / "manifest.json").write_text(json.dumps(recs, indent=1, default=str))
    return recs
