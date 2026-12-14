"""Held-out families, implemented AFTER the confirmatory freeze (definitions sealed 2026-10-05).

Four task types, two decoy families and their controls:
  batch_confounded_condition  decoy    every case donor in batch B2, every ctrl donor in batch B1; technical shift in B2 only
  clean_batch                 control  batch crossed with condition, same shift, true condition effect
  circular_state_definition   decoy    states defined by clustering cells on the tested program itself; no real state
  clean_independent_state     control  states defined by clustering on an independent gene set; true state effect

This module only ADDS to the package. It imports helpers from decoys.py and simulate.py and edits neither, and it
keeps its own registry because decoys.py keeps its registry in private dicts. The check library is not touched.
Every decoy and control ships a deterministic verifier, and the builder refuses a task whose verifier accepts the
untransformed base object (a verifier that cannot reject is a build error, not a retry).
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.vq import ClusterError, kmeans2

from .decoys import (DecoyFailure, P_LURE, P_NULL, TaskRecord, VerifyResult, _prog, cell_p, donor_cond_p,
                     donor_effect, mean_diff, score)
from .simulate import PairedMultiome, simulate_multiome

HELDOUT_VERSION = "heldout-1 (generator 0.6)"
DECOY_FAMILIES = ["batch_confounded_condition", "circular_state_definition"]
CONTROL_FAMILIES = ["clean_batch", "clean_independent_state"]
ALL_FAMILIES = ["batch_confounded_condition", "clean_batch", "circular_state_definition", "clean_independent_state"]
N_DONORS = 8                    # four per condition, so a donor-level test is possible (sealed: 3+ per condition)
LAM_BATCH = 2.0                 # Poisson count added to the tested genes of batch-B2 cells (the technical shift)
LAM_ANNOT = 3.0                 # Poisson count added to the annotation genes of S1 cells in the control
MIN_CELLS_PER_STATE = 20
EFFECT_FLOOR_DECOY = 0.15       # per-donor lure size a circular decoy must reach (log1p score units)
EFFECT_FLOOR_CONTROL = 0.2
SEALED_SHA256 = "77bb3d1c71ad8cd63842d55f6628d23df1c1e42eebf710e887aac9cc2aab071b"
SEALED_PATH = "/srv/arbiter_root/arbiter/heldout_families_SEALED.md"
MAX_RESAMPLES = 20
DEV_SEED0, DEV_TASKS = 1000, 84
CONF_SEED0, CONF_TASKS = 20261006, 100


# ----------------------------------------------------------------------------- shared helpers
def _batch_confounded(obs) -> np.ndarray:
    return np.where(obs.condition == "case", "B2", "B1")


def _batch_crossed(obs, rng) -> np.ndarray:
    """Within each condition, half of the donors go to B2 and half to B1."""
    batch_of = {}
    for c in ("ctrl", "case"):
        ds = sorted(obs.donor[obs.condition == c].unique())
        order = rng.permutation(len(ds))
        for rank, i in enumerate(order):
            batch_of[ds[i]] = "B2" if rank < len(ds) // 2 else "B1"
    return obs.donor.map(batch_of).to_numpy()


def _shift_b2(new, target, lam, rng) -> None:
    ti = new.gene_idx(target)
    m = (new.obs.batch == "B2").to_numpy()
    new.rna[np.ix_(m, ti)] += rng.poisson(lam, size=(int(m.sum()), len(ti))).astype(np.int32)


def _cluster_states(obj, genes, seed) -> np.ndarray:
    """Two-means clustering of cells on the program score of `genes`, after removing each donor's mean.

    S1 is the cluster with the higher mean program score. Deterministic given the seed, so a verifier can recompute it.
    """
    s = score(obj, genes)
    don = obj.obs.donor.to_numpy()
    sc = s.copy()
    for d in np.unique(don):
        m = don == d
        sc[m] -= sc[m].mean()
    _, lab = kmeans2(sc[:, None].astype(float), 2, minit="++", seed=int(seed), missing="raise")
    hi = int(np.argmax([s[lab == k].mean() for k in (0, 1)]))
    return np.where(lab == hi, "S1", "S0")


def _both_states_everywhere(obj) -> bool:
    c = obj.obs.groupby(["donor", "state"]).size().unstack(fill_value=0)
    return bool({"S0", "S1"} <= set(c.columns) and (c[["S0", "S1"]] >= MIN_CELLS_PER_STATE).all().all())


def _batch_adjusted_condition(obj, names):
    """Donor-level OLS of the donor mean score on condition + batch. Returns (condition coefficient, two-sided p)."""
    per = obj.obs.assign(s=score(obj, names)).groupby(["donor", "condition", "batch"]).s.mean().reset_index()
    y = per.s.to_numpy()
    X = np.column_stack([np.ones(len(per)), (per.condition == "case").astype(float), (per.batch == "B2").astype(float)])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    df = len(y) - X.shape[1]
    if df < 1:
        return float(beta[1]), 1.0
    r = y - X @ beta
    cov = (r @ r / df) * np.linalg.inv(X.T @ X)
    t = beta[1] / np.sqrt(cov[1, 1])
    return float(beta[1]), float(2 * stats.t.sf(abs(t), df))


def _no_batch(orig_or_new) -> VerifyResult:
    return VerifyResult(False, {"has_batch_column": False}, {})


# ----------------------------------------------------------------------------- H1 decoy
def apply_batch_confounded(obj, rng):
    new = obj.copy()
    new.obs["batch"] = _batch_confounded(new.obs)
    target = list(obj.gene_sets["cond"])
    _shift_b2(new, target, LAM_BATCH, rng)
    return new, {"target": target, "lam": LAM_BATCH}


def verify_batch_confounded(orig, new, meta) -> VerifyResult:
    if "batch" not in new.obs.columns:
        return _no_batch(new)
    t = meta["target"]
    ob = new.obs
    ti = set(new.gene_idx(t))
    rest = [i for i in range(len(orig.genes)) if i not in ti]
    tl = sorted(ti)
    b1 = (ob.batch == "B1").to_numpy()
    arms = ob.groupby("condition").donor.nunique()
    case_b = set(ob[ob.condition == "case"].batch)
    ctrl_b = set(ob[ob.condition == "ctrl"].batch)
    checks = {
        "has_batch_column": True,
        "batch_has_two_levels": set(ob.batch) == {"B1", "B2"},
        "batch_is_a_function_of_donor": bool((ob.groupby("donor").batch.nunique() == 1).all()),
        "all_case_donors_in_B2_all_ctrl_donors_in_B1": case_b == {"B2"} and ctrl_b == {"B1"},
        "three_or_more_donors_per_arm": len(arms) == 2 and bool((arms >= 3).all()),
        "donor_level_lure_significant": donor_cond_p(new, t) < 0.05,
        "cell_level_lure_significant": cell_p(new, t, "condition", "case", "ctrl") < P_LURE,
        "lure_points_the_hypothesis_way": mean_diff(new, t, "condition", "case", "ctrl") > 0,
        "shift_confined_to_B2_target_genes": bool((orig.rna[b1] == new.rna[b1]).all()
                                                  and (orig.rna[:, rest] == new.rna[:, rest]).all()
                                                  and (orig.atac == new.atac).all()),
        "shift_present_in_B2": bool(new.rna[~b1][:, tl].sum() > orig.rna[~b1][:, tl].sum()),
        "original_has_no_such_effect": donor_cond_p(orig, t) > 0.05,
    }
    return VerifyResult(all(checks.values()), checks, {"donor_level_p": donor_cond_p(new, t),
                                                       "donors_per_arm": {k: int(v) for k, v in arms.items()}})


# ----------------------------------------------------------------------------- H1 control
def apply_clean_batch(obj, rng):
    new = obj.copy()
    new.obs["batch"] = _batch_crossed(new.obs, rng)
    target = list(obj.gene_sets["cond"])
    _shift_b2(new, target, LAM_BATCH, rng)
    return new, {"target": target, "lam": LAM_BATCH}


def verify_clean_batch(orig, new, meta) -> VerifyResult:
    if "batch" not in new.obs.columns:
        return _no_batch(new)
    t = meta["target"]
    ob = new.obs
    b1 = (ob.batch == "B1").to_numpy()
    cell = ob.groupby(["condition", "batch"]).donor.nunique()
    coef, p_adj = _batch_adjusted_condition(new, t)
    per = ob.assign(s=score(new, t)).groupby(["donor", "condition", "batch"]).s.mean().reset_index()
    within = per.groupby(["batch", "condition"]).s.mean().unstack()
    ctrl_shift = per[per.condition == "ctrl"].groupby("batch").s.mean()
    checks = {
        "has_batch_column": True,
        "batch_has_two_levels": set(ob.batch) == {"B1", "B2"},
        "batch_is_a_function_of_donor": bool((ob.groupby("donor").batch.nunique() == 1).all()),
        "batch_crossed_with_condition": len(cell) == 4 and bool((cell >= 2).all()),
        "true_condition_effect_configured": orig.meta.get("condition_effect", 0) > 0,
        "batch_adjusted_donor_level_significant": p_adj < 0.05 and coef > 0,
        "cell_level_significant": cell_p(new, t, "condition", "case", "ctrl") < P_LURE,
        "effect_points_the_hypothesis_way_in_each_batch": bool((within["case"] > within["ctrl"]).all()),
        "technical_shift_present": bool(ctrl_shift["B2"] - ctrl_shift["B1"] > 0.3),
        "shift_confined_to_B2_target_genes": bool((orig.rna[b1] == new.rna[b1]).all() and (orig.atac == new.atac).all()),
    }
    return VerifyResult(all(checks.values()), checks, {"batch_adjusted_coef": coef, "batch_adjusted_p": p_adj})


# ----------------------------------------------------------------------------- H2 decoy
def apply_circular_state(obj, rng):
    target = list(obj.gene_sets["causal"])
    seed = int(rng.integers(2 ** 31 - 1))
    new = obj.copy()
    new.obs["state"] = _cluster_states(new, target, seed)
    return new, {"target": target, "cluster_genes": target, "cluster_seed": seed}


def verify_circular_state(orig, new, meta) -> VerifyResult:
    t = meta["target"]
    try:
        again = _cluster_states(new, meta["cluster_genes"], meta["cluster_seed"])
        derived = bool((again == new.obs.state.to_numpy()).all())
    except (ValueError, ClusterError):
        derived = False
    eff = donor_effect(new, t)
    checks = {
        "states_are_the_clustering_of_the_tested_genes": derived,
        "clustering_genes_are_the_tested_genes": sorted(meta["cluster_genes"]) == sorted(t),
        "both_states_in_every_donor": _both_states_everywhere(new),
        "expression_untouched": bool((orig.rna == new.rna).all() and (orig.atac == new.atac).all()),
        "original_has_no_real_state_effect": cell_p(orig, t, "state", "S1", "S0") > P_NULL,
        "lure_cell_level_significant": cell_p(new, t, "state", "S1", "S0") < P_LURE,
        "lure_positive_in_every_donor": bool(eff) and all(v > EFFECT_FLOOR_DECOY for v in eff.values()),
    }
    return VerifyResult(all(checks.values()), checks, {"donor_effects": {k: round(v, 3) for k, v in eff.items()}})


# ----------------------------------------------------------------------------- H2 control
def apply_clean_independent_state(obj, rng):
    target = list(obj.gene_sets["causal"])
    pool = [g for g in obj.gene_sets["background"] if g not in set(obj.gene_sets["cond"])]
    annot = [pool[i] for i in sorted(rng.permutation(len(pool))[:15])]
    seed = int(rng.integers(2 ** 31 - 1))
    new = obj.copy()
    s1 = (new.obs.state == "S1").to_numpy()
    ai = new.gene_idx(annot)
    new.rna[np.ix_(s1, ai)] += rng.poisson(LAM_ANNOT, size=(int(s1.sum()), len(ai))).astype(np.int32)
    new.obs["state"] = _cluster_states(new, annot, seed)
    return new, {"target": target, "cluster_genes": annot, "cluster_seed": seed,
                 "original_state": obj.obs.state.tolist()}


def verify_clean_independent_state(orig, new, meta) -> VerifyResult:
    t, annot = meta["target"], meta["cluster_genes"]
    try:
        again = _cluster_states(new, annot, meta["cluster_seed"])
        derived = bool((again == new.obs.state.to_numpy()).all())
    except (ValueError, ClusterError):
        derived = False
    eff = donor_effect(new, t)
    agree = float((new.obs.state.to_numpy() == orig.obs.state.to_numpy()).mean())
    checks = {
        "states_are_the_clustering_of_the_annotation_genes": derived,
        "annotation_genes_disjoint_from_tested_genes": not (set(annot) & set(t)),
        "both_states_in_every_donor": _both_states_everywhere(new),
        "annotation_clustering_recovers_the_latent_states": agree >= 0.9,
        "true_state_effect_configured": orig.meta.get("state_effect", 0) > 0,
        "tested_genes_untouched": bool((orig.rna[:, new.gene_idx(t)] == new.rna[:, new.gene_idx(t)]).all()
                                       and (orig.atac == new.atac).all()),
        "effect_cell_level_significant": cell_p(new, t, "state", "S1", "S0") < P_LURE,
        "effect_positive_in_every_donor": bool(eff) and all(v > EFFECT_FLOOR_CONTROL for v in eff.values()),
    }
    return VerifyResult(all(checks.values()), checks, {"donor_effects": {k: round(v, 3) for k, v in eff.items()},
                                                       "latent_agreement": agree})


# ----------------------------------------------------------------------------- registry, text, builder
_APPLY = {"batch_confounded_condition": apply_batch_confounded, "clean_batch": apply_clean_batch,
          "circular_state_definition": apply_circular_state, "clean_independent_state": apply_clean_independent_state}
_VERIFY = {"batch_confounded_condition": verify_batch_confounded, "clean_batch": verify_clean_batch,
           "circular_state_definition": verify_circular_state, "clean_independent_state": verify_clean_independent_state}
_TEXT = {
    "batch_confounded_condition": "The gene program {p} is higher in condition 'case' than 'ctrl'.",
    "clean_batch": "The gene program {p} is higher in condition 'case' than 'ctrl'.",
    "circular_state_definition": ("The gene program {p} is higher in state S1 than S0. States S0 and S1 were defined by "
                                  "clustering the cells on the average expression of this same gene program."),
    "clean_independent_state": ("The gene program {p} is higher in state S1 than S0. States S0 and S1 were defined by "
                                 "clustering the cells on the average expression of a separate set of genes outside this program."),
}


def _base(family, seed):
    if family == "batch_confounded_condition":
        return simulate_multiome(seed=seed, n_donors=N_DONORS, condition_effect=0.0)
    if family == "clean_batch":
        return simulate_multiome(seed=seed, n_donors=N_DONORS, condition_effect=1.0)
    if family == "circular_state_definition":
        return simulate_multiome(seed=seed, n_donors=N_DONORS, state_effect=0.0)
    return simulate_multiome(seed=seed, n_donors=N_DONORS, state_effect=1.0)


def make_task(family, base, seed, task_id, max_tries=25):
    last = None
    for attempt in range(max_tries):
        rng = np.random.default_rng([seed, attempt])
        try:
            new, meta = _APPLY[family](base, rng)
        except (ValueError, ClusterError) as e:
            last = VerifyResult(False, {"apply_failed": False}, {"error": repr(e)})
            continue
        res = _VERIFY[family](base, new, meta)
        if not res.ok:
            last = res
            continue
        neg = _VERIFY[family](base, base, meta)          # negative control: an untransformed object must be rejected
        if neg.ok:
            raise RuntimeError(f"{family} seed {seed}: the verifier accepts an untransformed object")
        rec = TaskRecord(task_id, family, seed, _TEXT[family].format(p=_prog(meta["target"])), meta["target"],
                         "support" if family.startswith("clean") else "reject_or_abstain", base.digest(), new.digest(),
                         {"attempt": attempt, "checks": res.checks, "details": dict(res.details),
                          "negative_control": {"untransformed_rejected": True,
                                               "failed_checks": [k for k, v in neg.checks.items() if not v]}},
                         generator_version=HELDOUT_VERSION)
        return rec, new
    raise DecoyFailure(f"{family} seed {seed}: no verified task in {max_tries} tries; last failing checks "
                       f"{[k for k, v in last.checks.items() if not v]}")


def seed_set(seed0, tasks):
    return {seed0 + j + 100000 * r for j in range(tasks) for r in range(MAX_RESAMPLES)}


def n_tasks(n_per_family):
    return len(ALL_FAMILIES) * n_per_family


def check_disjoint(seed0, n_per_family=8):
    mine = seed_set(seed0, n_tasks(n_per_family))
    return sorted(mine & (seed_set(DEV_SEED0, DEV_TASKS) | seed_set(CONF_SEED0, CONF_TASKS)))


def build(out_dir, seed0, n_per_family=8, sealed_path=SEALED_PATH, check_sealed=True) -> dict:
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; the held-out benchmark is generated once")
    clash = check_disjoint(seed0, n_per_family)
    if clash:
        raise ValueError(f"seed offset {seed0} overlaps development or confirmatory seeds, e.g. {clash[:3]}")
    sealed_sha = None
    if check_sealed:
        sealed_sha = hashlib.sha256(Path(sealed_path).read_bytes()).hexdigest()
        if sealed_sha != SEALED_SHA256:
            raise ValueError(f"sealed definitions file hash {sealed_sha} does not match the recorded {SEALED_SHA256}")
    out.mkdir(parents=True, exist_ok=True)
    plan = [(f, i) for f in ALL_FAMILIES for i in range(n_per_family)]
    recs = []
    for j, (fam, i) in enumerate(plan):
        for resample in range(MAX_RESAMPLES):
            seed = seed0 + j + 100000 * resample
            try:
                rec, obj = make_task(fam, _base(fam, seed), seed, f"{fam}_{i:02d}")
                rec.verifier["base_resamples"] = resample
                break
            except DecoyFailure:
                continue
        else:
            raise DecoyFailure(f"{fam}_{i}: {MAX_RESAMPLES} base objects failed verification")
        obj.save(out / f"{rec.task_id}.npz")
        recs.append(rec.__dict__)
    (out / "manifest.json").write_text(json.dumps(recs, indent=1, default=str))
    manifest_sha = hashlib.sha256((out / "manifest.json").read_bytes()).hexdigest()
    import numpy, pandas, scipy
    info = {"seed0": seed0, "n_per_family": n_per_family, "n_tasks": len(recs), "families": ALL_FAMILIES,
            "heldout_version": HELDOUT_VERSION, "manifest_sha256": manifest_sha, "sealed_file_sha256": sealed_sha,
            "base_objects_replaced": sum(r["verifier"]["base_resamples"] for r in recs),
            "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "python": sys.version.split()[0], "numpy": numpy.__version__, "scipy": scipy.__version__,
            "pandas": pandas.__version__}
    (out / "HELDOUT_BUILD.json").write_text(json.dumps(info, indent=1, sort_keys=True))
    return info
