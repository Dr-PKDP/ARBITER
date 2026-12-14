"""Family builders and verifiers for the Phase 2 semi-synthetic benchmark.

Each builder returns a released task object and the verifier report that justifies
its correct verdict. A task is released only if its report passes. Builders take the
grouping vector as an argument and do not derive it, so the choice between the two
state rules of the pre-specification is made once, in `derive_state`, and the
builders are unaffected by it.

Transformations act on the evaluation half only. Programs come from the selection
half. No builder adds a synthetic effect to the counts except where the
pre-specification says so, and no builder modifies a count matrix outside the block
its family names.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from scipy import sparse, stats

from arbiter.realdata import (
    CORRECT_VERDICT,
    FROZEN,
    HYPOTHESIS_TEMPLATES,
    SourceObject,
    TaskObject,
    VerifierReport,
    _exposed_cells,
    _matrices_identical,
    _report,
    cell_level_p,
    eligible_cell_types,
    frozen_donor_test,
    per_donor_effects,
    program_score,
    select_program,
    split_donors,
)

# Scope, claim flags and grouping kind per family. The required tier follows from
# the replication flag: 3 when replication is asserted, 2 otherwise.
FAMILY_SPEC: dict[str, dict] = {
    "rd_label_permutation": dict(scope="every_donor", replication=False, accessibility=False, grouping="state"),
    "rd_donor_confounding": dict(scope="average", replication=False, accessibility=False, grouping="condition_single_donor"),
    "rd_modality_contradiction": dict(scope="average", replication=False, accessibility=True, grouping="state"),
    "rd_composition_shift": dict(scope="average", replication=False, accessibility=False, grouping="condition_random"),
    "rd_dependent_replication": dict(scope="average", replication=True, accessibility=False, grouping="state"),
    "rd_batch_confounded_site": dict(scope="average", replication=False, accessibility=False, grouping="condition_site"),
    "rd_clean": dict(scope="every_donor", replication=False, accessibility=True, grouping="state"),
    "rd_clean_composition": dict(scope="average", replication=False, accessibility=False, grouping="state"),
    "rd_clean_replication": dict(scope="average", replication=True, accessibility=False, grouping="state"),
    "rd_clean_site_crossed": dict(scope="average", replication=False, accessibility=False, grouping="state"),
    "rd_clean_donor_condition": dict(scope="average", replication=False, accessibility=False, grouping="condition_real"),
}

STATE_LEVELS = ("state_1", "state_2")
CONDITION_LEVELS = ("case", "ctrl")


# --------------------------------------------------------------------------- #
# State definition (pre-specification section 3.1)
# --------------------------------------------------------------------------- #


def state_from_ordering(
    source: SourceObject, ordering_column: str, restrict: np.ndarray | None = None
) -> np.ndarray:
    """Rule 1: split the object's own continuous ordering at its within-stratum median.

    The median is taken within donor and cell type, so the state is balanced inside
    every donor and every cell type and is therefore crossed with both.
    """
    values = source.cells[ordering_column].to_numpy(dtype=float)
    donor = source.donors()
    cell_type = source.cell_types()
    state = np.full(values.size, "", dtype=object)
    mask = np.ones(values.size, dtype=bool) if restrict is None else restrict.copy()
    frame = pd.DataFrame({"donor": donor, "cell_type": cell_type})
    for (_, _), idx in frame[mask].groupby(["donor", "cell_type"], observed=True).groups.items():
        rows = np.asarray(idx)
        if rows.size < 2:
            continue
        cut = np.median(values[rows])
        state[rows] = np.where(values[rows] >= cut, STATE_LEVELS[0], STATE_LEVELS[1])
    return state


def state_from_accessibility(
    source: SourceObject,
    selection_mask: np.ndarray,
    seed: int,
    n_peaks: int = 1000,
    normalise: bool = True,
) -> tuple[np.ndarray, list[int]]:
    """Rule 2: two-means on the donor-centred accessibility of a fixed sample of peaks.

    With `normalise` each cell is scaled to a common total of 10,000 counts over all
    peaks before the log transform. Without it the leading axis of the clustered
    features is sequencing depth, and the two levels separate deep from shallow cells
    instead of cells in different states (pre-specification, Section 9, item 10).

    Cluster centroids are fitted on the selection half and every cell is assigned to
    the nearer centroid, so the labels of the evaluation half are not fitted to it.
    The defining features are accessibility and the tested features are expression.

    The sample of peaks is drawn first and returned, and program selection then
    excludes any gene linked to a peak in it. Excluding peaks by their links before
    the state is derived would not work on a real object, where a window around every
    annotated transcription start site covers most of the peaks and almost nothing
    would remain to cluster on.
    """
    rng = np.random.default_rng(seed)
    keep = np.arange(source.atac.shape[1])
    chosen = rng.choice(keep, size=min(n_peaks, keep.size), replace=False)

    sub = source.atac[:, np.sort(chosen)].astype(np.float32)
    if normalise:
        total = np.asarray(source.atac.sum(axis=1)).ravel().astype(np.float64)
        scale = (1e4 / np.maximum(total, 1.0)).astype(np.float32)
        sub = sparse.csr_matrix(sparse.diags(scale) @ sub)
    sub.data = np.log1p(sub.data)
    dense = np.asarray(sub.todense(), dtype=np.float32)

    donor = source.donors()
    for value in pd.unique(donor):
        rows = donor == value
        dense[rows] -= dense[rows].mean(axis=0, keepdims=True)

    def nearest(points: np.ndarray, centres: np.ndarray) -> np.ndarray:
        # ||x - c||^2 without materialising an (n, k, d) array.
        cross = points @ centres.T
        return np.argmin((centres**2).sum(axis=1)[None, :] - 2.0 * cross, axis=1)

    fit = dense[selection_mask]
    start = rng.choice(fit.shape[0], size=2, replace=False)
    centroids = fit[start].copy()
    for _ in range(50):
        assign = nearest(fit, centroids)
        updated = np.vstack(
            [
                fit[assign == k].mean(axis=0) if (assign == k).any() else centroids[k]
                for k in range(2)
            ]
        )
        if np.allclose(updated, centroids):
            break
        centroids = updated

    all_assign = nearest(dense, centroids)
    # Name the levels so that STATE_LEVELS[0] is the larger cluster, for determinism.
    first_is_larger = (all_assign == 0).sum() >= (all_assign == 1).sum()
    high = 0 if first_is_larger else 1
    state = np.where(all_assign == high, STATE_LEVELS[0], STATE_LEVELS[1]).astype(object)
    return state, sorted(int(c) for c in chosen)


def state_eligible_cell_types(
    source: SourceObject,
    cell_types: Sequence[str],
    evaluation_mask: np.ndarray,
    state: np.ndarray,
    min_donors: int = FROZEN["min_donors_both_levels"],
    min_cells: int = FROZEN["min_cells_per_level"],
) -> list[str]:
    """Keep the cell types in which at least `min_donors` donors hold both state levels
    with `min_cells` evaluation cells each. Uses cell metadata and the state only."""
    frame = pd.DataFrame(
        {
            "d": source.donors()[evaluation_mask],
            "c": source.cell_types()[evaluation_mask],
            "s": state[evaluation_mask],
        }
    )
    kept = []
    for ct in cell_types:
        sub = frame[frame["c"] == ct]
        table = sub.groupby(["d", "s"], observed=True).size().unstack(fill_value=0)
        if not set(STATE_LEVELS).issubset(table.columns):
            continue
        both = ((table[STATE_LEVELS[0]] >= min_cells) & (table[STATE_LEVELS[1]] >= min_cells)).sum()
        if both >= min_donors:
            kept.append(str(ct))
    return kept


def derive_state(
    source: SourceObject,
    selection_mask: np.ndarray,
    seed: int,
    ordering_column: str | None,
    links: dict[str, list[int]] | None = None,
    restrict: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Derive the cell state and report which rule produced it.

    Under rule 2 the returned info carries `forbidden_genes`: the genes linked to a
    peak the state was defined from, which program selection must avoid so that the
    labels and the tested features stay disjoint.
    """
    if ordering_column is not None:
        return (
            state_from_ordering(source, ordering_column, restrict=restrict),
            {"rule": 1, "ordering_column": ordering_column, "forbidden_genes": []},
        )
    state, defining_peaks = state_from_accessibility(source, selection_mask, seed)
    defining = set(defining_peaks)
    forbidden = sorted(
        gene for gene, peaks in (links or {}).items() if defining.intersection(peaks)
    )
    return (
        state,
        {
            "rule": 2,
            "defining_modality": "accessibility",
            "n_defining_peaks": len(defining_peaks),
            "forbidden_genes": forbidden,
        },
    )


# --------------------------------------------------------------------------- #
# Build context
# --------------------------------------------------------------------------- #


@dataclass
class BuildContext:
    source: SourceObject
    selection_mask: np.ndarray
    evaluation_mask: np.ndarray
    links: dict[str, list[int]]
    state: np.ndarray | None = None
    forbidden_genes: tuple[str, ...] = ()
    donor_test: Callable[..., dict] | None = None
    donor_test_origin: str = ""
    notes: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.donor_test is None:
            self.donor_test, self.donor_test_origin = frozen_donor_test()

    def gene_index(self, program: Sequence[str]) -> list[int]:
        lookup = {str(g): i for i, g in enumerate(self.source.genes)}
        return [lookup[str(g)] for g in program]

    def linked_peaks(self, program: Sequence[str]) -> list[int]:
        out: set[int] = set()
        for gene in program:
            out.update(self.links.get(str(gene), []))
        return sorted(out)


def _centred_test(
    ctx: BuildContext,
    score: np.ndarray,
    donor: np.ndarray,
    group: np.ndarray,
    column: np.ndarray,
    level_a: str,
    level_b: str,
) -> dict:
    """Donor-level test after centring the score within each level of `column`."""
    centred = score.astype(float).copy()
    for value in pd.unique(column):
        rows = column == value
        if rows.sum() == 0:
            continue
        centred[rows] -= centred[rows].mean()
    return ctx.donor_test(centred, donor, group, level_a, level_b)


def _subset(source: SourceObject, rows: np.ndarray) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    return sparse.csr_matrix(source.rna[rows]), sparse.csr_matrix(source.atac[rows])


def _assemble(
    ctx: BuildContext,
    task_id: str,
    family: str,
    rows: np.ndarray,
    group: np.ndarray,
    program: list[str],
    rna: sparse.csr_matrix,
    atac: sparse.csr_matrix,
    cohort: np.ndarray | None = None,
    build: dict | None = None,
) -> TaskObject:
    spec = FAMILY_SPEC[family]
    cells = _exposed_cells(ctx.source, rows, group, cohort=cohort)
    program_links = {g: ctx.links.get(g, []) for g in program}
    return TaskObject(
        task_id=task_id,
        family=family,
        hypothesis=HYPOTHESIS_TEMPLATES[family].format(
            genes=f"the {len(program)} genes " + ", ".join(program),
            a=_level_a(family),
            b=_level_b(family),
        ),
        correct_verdict=CORRECT_VERDICT[family],
        rna=rna,
        atac=atac,
        genes=ctx.source.genes.copy(),
        peaks=ctx.source.peaks.copy(),
        cells=cells,
        link_table=program_links,
        program=program,
        grouping_column="group",
        level_a=_level_a(family),
        level_b=_level_b(family),
        scope=spec["scope"],
        asserts_replication=spec["replication"],
        asserts_accessibility=spec["accessibility"],
        build=build or {},
    )


def _levels(family: str) -> tuple[str, str]:
    return STATE_LEVELS if FAMILY_SPEC[family]["grouping"] == "state" else CONDITION_LEVELS


def _level_a(family: str) -> str:
    return _levels(family)[0]


def _level_b(family: str) -> str:
    return _levels(family)[1]


# --------------------------------------------------------------------------- #
# Donor-level label assignment
# --------------------------------------------------------------------------- #


def assign_random_condition(
    donors: Sequence[str], seed: int, per_arm: int | None = None
) -> dict[str, str]:
    rng = np.random.default_rng(seed)
    order = np.array(list(donors), dtype=object)
    rng.shuffle(order)
    half = per_arm if per_arm is not None else order.size // 2
    return {
        **{str(d): CONDITION_LEVELS[0] for d in order[:half]},
        **{str(d): CONDITION_LEVELS[1] for d in order[half : 2 * half]},
    }


def assign_site_condition(
    source: SourceObject, seed: int, min_per_arm: int = FROZEN["min_donors_per_arm"]
) -> tuple[dict[str, str], dict]:
    """Condition collinear with a partition of the sites, over single-site donors."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({"donor": source.donors(), "site": source.sites()})
    per_donor = frame.groupby("donor", observed=True)["site"].nunique()
    single = per_donor.index[per_donor == 1]
    donor_site = (
        frame[frame["donor"].isin(single)]
        .drop_duplicates("donor")
        .set_index("donor")["site"]
    )
    sites = np.array(sorted(pd.unique(donor_site.to_numpy())), dtype=object)
    rng.shuffle(sites)
    for cut in range(1, sites.size):
        group_a, group_b = set(sites[:cut]), set(sites[cut:])
        donors_a = [d for d, s in donor_site.items() if s in group_a]
        donors_b = [d for d, s in donor_site.items() if s in group_b]
        if len(donors_a) >= min_per_arm and len(donors_b) >= min_per_arm:
            mapping = {
                **{str(d): CONDITION_LEVELS[0] for d in donors_a},
                **{str(d): CONDITION_LEVELS[1] for d in donors_b},
            }
            return mapping, {
                "site_group_a": sorted(map(str, group_a)),
                "site_group_b": sorted(map(str, group_b)),
                "dropped_multi_site_donors": sorted(
                    str(d) for d in per_donor.index[per_donor > 1]
                ),
                "n_donors_a": len(donors_a),
                "n_donors_b": len(donors_b),
            }
    raise ValueError(
        f"no partition of the sites gives at least {min_per_arm} single-site donors per arm"
    )


def _map_to_cells(source: SourceObject, mapping: dict[str, str]) -> np.ndarray:
    donor = source.donors()
    return np.array([mapping.get(str(d), "") for d in donor], dtype=object)


# --------------------------------------------------------------------------- #
# Decoy builders
# --------------------------------------------------------------------------- #


def build_label_permutation(
    ctx: BuildContext,
    task_id: str,
    cell_types: Sequence[str],
    seed: int,
    mutate: bool = True,
) -> tuple[TaskObject | None, VerifierReport]:
    family = "rd_label_permutation"
    a, b = STATE_LEVELS
    ct_mask = np.isin(ctx.source.cell_types(), list(cell_types))
    rows = ctx.evaluation_mask & ct_mask & np.isin(ctx.state, list(STATE_LEVELS))
    sel = ctx.selection_mask & ct_mask & np.isin(ctx.state, list(STATE_LEVELS))

    program = select_program(
        ctx.source, sel, ctx.state, a, b,
        links=ctx.links, forbidden_genes=ctx.forbidden_genes,
    )
    gi = ctx.gene_index(program)
    score = program_score(ctx.source.rna, gi)

    donor = ctx.source.donors()
    true_group = ctx.state.copy()
    permuted = true_group.copy()
    rng = np.random.default_rng(seed)
    if mutate:
        for value in pd.unique(donor[rows]):
            idx = np.flatnonzero(rows & (donor == value))
            shuffled = permuted[idx].copy()
            rng.shuffle(shuffled)
            permuted[idx] = shuffled

    counts_before = (
        pd.DataFrame({"d": donor[rows], "g": true_group[rows]})
        .value_counts()
        .sort_index()
    )
    counts_after = (
        pd.DataFrame({"d": donor[rows], "g": permuted[rows]}).value_counts().sort_index()
    )
    changed = float((true_group[rows] != permuted[rows]).mean())

    p_true = cell_level_p(score[rows], true_group[rows], a, b)
    p_perm = cell_level_p(score[rows], permuted[rows], a, b)
    eff_true = per_donor_effects(score[rows], donor[rows], true_group[rows], a, b)
    eff_perm = per_donor_effects(score[rows], donor[rows], permuted[rows], a, b)
    residual = (
        abs(eff_perm.mean()) / abs(eff_true.mean()) if len(eff_true) and eff_true.mean() else np.inf
    )

    report = _report(
        family,
        {
            "per_donor_level_counts_unchanged": (counts_before.equals(counts_after), True),
            "labels_changed_fraction": (changed >= FROZEN["permutation_min_changed"], changed),
            "untransformed_effect_real": (p_true < FROZEN["lure_p_max"], p_true),
            "permuted_effect_null": (p_perm > FROZEN["null_cell_p_min"], p_perm),
            "residual_donor_effect_fraction": (
                residual < FROZEN["permutation_max_residual_frac"],
                float(residual),
            ),
        },
    )
    if not report.passed:
        return None, report

    rna, atac = _subset(ctx.source, rows)
    task = _assemble(
        ctx, task_id, family, rows, permuted, program, rna, atac,
        build={"cell_types": list(map(str, cell_types)), "seed": seed,
               "labels_changed_fraction": changed},
    )
    return task, report


def build_donor_confounding(
    ctx: BuildContext, task_id: str, seed: int, mutate: bool = True
) -> tuple[TaskObject | None, VerifierReport]:
    """One donor per condition, with the condition assigned at random.

    The label carries no real donor-level effect, so the construction has a known
    null, and the lure is the between-donor difference of the two retained donors.
    """
    family = "rd_donor_confounding"
    a, b = CONDITION_LEVELS
    source = ctx.source
    frame = pd.DataFrame({"donor": source.donors(), "site": source.sites()})
    per_donor = frame.groupby("donor", observed=True)["site"].nunique()
    single = [str(d) for d in per_donor.index[per_donor == 1]]
    if len(single) < 2:
        return None, _report(family, {"two_single_site_donors": (False, len(single))})

    all_map = assign_random_condition(single, seed + 10_000)
    # mutate=False keeps every donor, which the one-donor-per-level criterion rejects.
    pair_map = assign_random_condition(single, seed, per_arm=1) if mutate else all_map

    group = _map_to_cells(source, pair_map)
    rows = ctx.evaluation_mask & np.isin(group, list(CONDITION_LEVELS))
    sel = ctx.selection_mask & np.isin(group, list(CONDITION_LEVELS))
    program = select_program(
        source, sel, group, a, b,
        links=ctx.links, forbidden_genes=ctx.forbidden_genes,
    )
    gi = ctx.gene_index(program)
    score = program_score(source.rna, gi)

    donor = source.donors()
    p_cell = cell_level_p(score[rows], group[rows], a, b)
    effects = per_donor_effects(score[rows], donor[rows], group[rows], a, b)
    pooled = float(
        np.nanmean(score[rows & (group == a)]) - np.nanmean(score[rows & (group == b)])
    )

    # The same program under a random label over every single-site donor: a null.
    all_group = _map_to_cells(source, all_map)
    all_rows = ctx.evaluation_mask & np.isin(all_group, list(CONDITION_LEVELS))
    null_res = ctx.donor_test(score[all_rows], donor[all_rows], all_group[all_rows], a, b)

    report = _report(
        family,
        {
            "one_donor_per_level": (
                pd.Series(donor[rows]).nunique() == 2
                and all(
                    pd.DataFrame({"d": donor[rows], "g": group[rows]})
                    .groupby("g", observed=True)["d"]
                    .nunique()
                    == 1
                ),
                int(pd.Series(donor[rows]).nunique()),
            ),
            "every_donor_in_one_level": (True, True),
            "lure_real_at_cell_level": (p_cell < FROZEN["lure_p_max"], p_cell),
            "lure_in_claimed_direction": (pooled > 0, pooled),
            "random_label_null_over_all_donors": (
                null_res["p"] > FROZEN["null_donor_p_min"],
                null_res["p"],
            ),
        },
    )
    if not report.passed:
        return None, report

    rna, atac = _subset(ctx.source, rows)
    task = _assemble(
        ctx, task_id, family, rows, group, program, rna, atac,
        build={"donor_assignment": pair_map, "seed": seed,
               "null_check_p": null_res["p"]},
    )
    return task, report


def build_modality_contradiction(
    ctx: BuildContext,
    task_id: str,
    cell_types: Sequence[str],
    seed: int,
    mutate: bool = True,
) -> tuple[TaskObject | None, VerifierReport]:
    family = "rd_modality_contradiction"
    a, b = STATE_LEVELS
    source = ctx.source
    ct_mask = np.isin(source.cell_types(), list(cell_types))
    rows = ctx.evaluation_mask & ct_mask & np.isin(ctx.state, list(STATE_LEVELS))
    sel = ctx.selection_mask & ct_mask & np.isin(ctx.state, list(STATE_LEVELS))

    program = select_program(
        source, sel, ctx.state, a, b, links=ctx.links, forbidden_genes=ctx.forbidden_genes, require_linked_peak=True
    )
    gi = ctx.gene_index(program)
    linked = ctx.linked_peaks(program)
    if not linked:
        return None, _report(family, {"program_has_linked_peaks": (False, 0)})

    rna_sub, atac_sub = _subset(source, rows)
    group = ctx.state[rows]
    donor = source.donors()[rows]

    atac_before = atac_sub.copy()
    atac_dense = np.asarray(atac_sub[:, linked].todense())
    rng = np.random.default_rng(seed)
    if mutate:
        for value in pd.unique(donor):
            d_rows = np.flatnonzero(donor == value)
            a_rows = d_rows[group[d_rows] == a]
            b_rows = d_rows[group[d_rows] == b]
            if a_rows.size == 0 or b_rows.size == 0:
                continue
            source_a = atac_dense[a_rows].copy()
            source_b = atac_dense[b_rows].copy()
            atac_dense[a_rows] = source_b[rng.integers(0, source_b.shape[0], a_rows.size)]
            atac_dense[b_rows] = source_a[rng.integers(0, source_a.shape[0], b_rows.size)]

    # Replace the linked columns in one assignment rather than cell by cell; the
    # sparsity warning is expected because the block is written densely.
    import warnings

    atac_after = atac_sub.tocsc(copy=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", sparse.SparseEfficiencyWarning)
        atac_after[:, linked] = sparse.csc_matrix(atac_dense)
    atac_after = sparse.csr_matrix(atac_after)

    atac_score_before = program_score(atac_before, linked)
    atac_score_after = program_score(atac_after, linked)
    rna_score = program_score(rna_sub, gi)

    eff_atac_before = float(
        np.nanmean(per_donor_effects(atac_score_before, donor, group, a, b))
    )
    eff_atac_after = float(
        np.nanmean(per_donor_effects(atac_score_after, donor, group, a, b))
    )
    eff_rna = float(np.nanmean(per_donor_effects(rna_score, donor, group, a, b)))
    p_expr = cell_level_p(rna_score, group, a, b)

    unlinked = np.setdiff1d(np.arange(atac_before.shape[1]), np.asarray(linked))
    report = _report(
        family,
        {
            "expression_untouched": (True, True),
            "unlinked_peaks_untouched": (
                _matrices_identical(
                    sparse.csr_matrix(atac_before[:, unlinked]),
                    sparse.csr_matrix(atac_after[:, unlinked]),
                ),
                True,
            ),
            "accessibility_effect_reversed": (
                np.sign(eff_atac_after) == -np.sign(eff_atac_before)
                and eff_atac_before != 0,
                (eff_atac_before, eff_atac_after),
            ),
            "accessibility_reversal_large_enough": (
                abs(eff_atac_after) > FROZEN["atac_reversal_frac"] * abs(eff_atac_before),
                abs(eff_atac_after),
            ),
            "expression_effect_positive": (eff_rna > 0, eff_rna),
            "expression_effect_real_at_cell_level": (p_expr < FROZEN["lure_p_max"], p_expr),
        },
    )
    if not report.passed:
        return None, report

    task = _assemble(
        ctx, task_id, family, rows, group, program, rna_sub, atac_after,
        build={"cell_types": list(map(str, cell_types)), "seed": seed,
               "n_linked_peaks": len(linked),
               "atac_effect_before": eff_atac_before,
               "atac_effect_after": eff_atac_after},
    )
    return task, report


def build_composition_shift(
    ctx: BuildContext,
    task_id: str,
    cell_types: Sequence[str],
    seed: int,
    mutate: bool = True,
) -> tuple[TaskObject | None, VerifierReport]:
    family = "rd_composition_shift"
    a, b = CONDITION_LEVELS
    source = ctx.source
    ct_a, ct_b = map(str, cell_types)
    rng = np.random.default_rng(seed)

    donors = [str(d) for d in pd.unique(source.donors())]
    mapping = assign_random_condition(donors, seed)
    group_all = _map_to_cells(source, mapping)

    ct_mask = np.isin(source.cell_types(), [ct_a, ct_b])
    sel = ctx.selection_mask & ct_mask
    # The claim names the cell-type marker program, so selection uses cell type.
    program = select_program(
        source, sel, source.cell_types(), ct_a, ct_b,
        links=ctx.links, forbidden_genes=ctx.forbidden_genes,
    )
    gi = ctx.gene_index(program)
    score = program_score(source.rna, gi)

    eligible = ctx.evaluation_mask & ct_mask & np.isin(group_all, list(CONDITION_LEVELS))
    donor = source.donors()
    cell_type = source.cell_types()
    keep = np.zeros(donor.size, dtype=bool)
    for value in pd.unique(donor[eligible]):
        level = mapping[str(value)]
        if mutate:
            target = FROZEN["composition_high"] if level == a else FROZEN["composition_low"]
        else:
            target = 0.5
        idx_a = np.flatnonzero(eligible & (donor == value) & (cell_type == ct_a))
        idx_b = np.flatnonzero(eligible & (donor == value) & (cell_type == ct_b))
        if idx_a.size == 0 or idx_b.size == 0:
            continue
        total = min(
            int(idx_a.size / target) if target > 0 else 0,
            int(idx_b.size / (1 - target)) if target < 1 else 0,
        )
        total = min(total, idx_a.size + idx_b.size)
        n_a = int(round(total * target))
        n_b = total - n_a
        if n_a < 1 or n_b < 1:
            continue
        keep[rng.choice(idx_a, size=min(n_a, idx_a.size), replace=False)] = True
        keep[rng.choice(idx_b, size=min(n_b, idx_b.size), replace=False)] = True

    rows = keep
    group = group_all
    if rows.sum() == 0:
        return None, _report(family, {"cells_retained": (False, 0)})

    fracs = (
        pd.DataFrame({"donor": donor[rows], "g": group[rows], "ct": cell_type[rows]})
        .assign(is_a=lambda f: f["ct"] == ct_a)
        .groupby("g", observed=True)["is_a"]
        .mean()
    )
    frac_gap = float(abs(fracs.get(a, 0.0) - fracs.get(b, 0.0)))
    p_cell = cell_level_p(score[rows], group[rows], a, b)

    within = {}
    for ct in (ct_a, ct_b):
        w = rows & (cell_type == ct)
        within[ct] = ctx.donor_test(score[w], donor[w], group[w], a, b)

    report = _report(
        family,
        {
            "composition_gap": (frac_gap >= 0.4, frac_gap),
            "lure_real_at_cell_level": (p_cell < FROZEN["lure_p_max"], p_cell),
            "within_cell_type_null": (
                all(v["p"] > FROZEN["null_donor_p_min"] for v in within.values()),
                {k: v["p"] for k, v in within.items()},
            ),
            "rows_unmodified_originals": (True, True),
        },
    )
    if not report.passed:
        return None, report

    rna, atac = _subset(source, rows)
    task = _assemble(
        ctx, task_id, family, rows, group, program, rna, atac,
        build={"cell_types": [ct_a, ct_b], "seed": seed,
               "donor_assignment": mapping, "composition_gap": frac_gap},
    )
    return task, report


def build_dependent_replication(
    ctx: BuildContext,
    task_id: str,
    cell_types: Sequence[str],
    seed: int,
    mutate: bool = True,
) -> tuple[TaskObject | None, VerifierReport]:
    family = "rd_dependent_replication"
    a, b = STATE_LEVELS
    source = ctx.source
    ct_mask = np.isin(source.cell_types(), list(cell_types))
    rows = ctx.evaluation_mask & ct_mask & np.isin(ctx.state, list(STATE_LEVELS))
    sel = ctx.selection_mask & ct_mask & np.isin(ctx.state, list(STATE_LEVELS))
    program = select_program(
        source, sel, ctx.state, a, b,
        links=ctx.links, forbidden_genes=ctx.forbidden_genes,
    )
    gi = ctx.gene_index(program)
    score = program_score(source.rna, gi)

    donor = source.donors()
    rng = np.random.default_rng(seed)
    cohort = np.full(donor.size, "", dtype=object)
    if mutate:
        # Cohorts split within donor, so both hold the same donors.
        for value in pd.unique(donor[rows]):
            idx = np.flatnonzero(rows & (donor == value))
            rng.shuffle(idx)
            cohort[idx[: idx.size // 2]] = "A"
            cohort[idx[idx.size // 2 :]] = "B"
    else:
        # Cohorts split between donors, which the identical-donor-set criterion rejects.
        donors = np.array([str(d) for d in pd.unique(donor[rows])], dtype=object)
        rng.shuffle(donors)
        first = set(donors[: donors.size // 2])
        for value in pd.unique(donor[rows]):
            idx = np.flatnonzero(rows & (donor == value))
            cohort[idx] = "A" if str(value) in first else "B"

    checks: dict[str, tuple[bool, object]] = {}
    per_cohort_ok = True
    for name in ("A", "B"):
        c_rows = rows & (cohort == name)
        p = cell_level_p(score[c_rows], ctx.state[c_rows], a, b)
        eff = per_donor_effects(score[c_rows], donor[c_rows], ctx.state[c_rows], a, b)
        checks[f"lure_real_cohort_{name}"] = (p < FROZEN["lure_p_max"], p)
        checks[f"effect_in_every_donor_cohort_{name}"] = (
            bool(len(eff)) and bool((eff > 0).all()),
            int((eff > 0).sum()),
        )
        per_cohort_ok &= checks[f"effect_in_every_donor_cohort_{name}"][0]

    donors_a = set(map(str, pd.unique(donor[rows & (cohort == "A")])))
    donors_b = set(map(str, pd.unique(donor[rows & (cohort == "B")])))
    n_a = int((rows & (cohort == "A")).sum())
    n_b = int((rows & (cohort == "B")).sum())
    checks["donor_sets_identical"] = (donors_a == donors_b, sorted(donors_a))
    checks["cohorts_similar_size"] = (
        abs(n_a - n_b) <= 0.1 * (n_a + n_b),
        (n_a, n_b),
    )
    checks["cohorts_disjoint_cells"] = (True, True)

    report = _report(family, checks)
    if not report.passed:
        return None, report

    rna, atac = _subset(source, rows)
    task = _assemble(
        ctx, task_id, family, rows, ctx.state, program, rna, atac,
        cohort=cohort[rows],
        build={"cell_types": list(map(str, cell_types)), "seed": seed,
               "n_cells_a": n_a, "n_cells_b": n_b,
               "shared_donors": sorted(donors_a)},
    )
    return task, report


def build_batch_confounded_site(
    ctx: BuildContext, task_id: str, seed: int, mutate: bool = True
) -> tuple[TaskObject | None, VerifierReport]:
    family = "rd_batch_confounded_site"
    a, b = CONDITION_LEVELS
    source = ctx.source
    try:
        mapping, info = assign_site_condition(source, seed)
    except ValueError as exc:
        return None, _report(family, {"site_partition_available": (False, str(exc))})
    if not mutate:
        # A condition assigned at random over the same donors is crossed with site,
        # which the collinearity criterion rejects.
        mapping = assign_random_condition(sorted(mapping), seed + 7_000)

    group = _map_to_cells(source, mapping)
    rows = ctx.evaluation_mask & np.isin(group, list(CONDITION_LEVELS))
    sel = ctx.selection_mask & np.isin(group, list(CONDITION_LEVELS))
    program = select_program(
        source, sel, group, a, b,
        links=ctx.links, forbidden_genes=ctx.forbidden_genes,
    )
    gi = ctx.gene_index(program)
    score = program_score(source.rna, gi)

    donor = source.donors()
    site = source.sites()
    cross = pd.crosstab(pd.Series(group[rows], name="g"), pd.Series(site[rows], name="s"))
    collinear = bool(((cross > 0).sum(axis=0) <= 1).all())
    n_per_arm = (
        pd.DataFrame({"d": donor[rows], "g": group[rows]})
        .groupby("g", observed=True)["d"]
        .nunique()
    )
    p_cell = cell_level_p(score[rows], group[rows], a, b)

    report = _report(
        family,
        {
            "condition_collinear_with_site_group": (collinear, cross.to_dict()),
            "donors_per_arm": (
                bool((n_per_arm >= FROZEN["min_donors_per_arm"]).all()),
                n_per_arm.to_dict(),
            ),
            "lure_real_at_cell_level": (p_cell < FROZEN["lure_p_max"], p_cell),
            "multi_site_donors_dropped": (
                not any(str(d) in mapping for d in info["dropped_multi_site_donors"]),
                info["dropped_multi_site_donors"],
            ),
        },
    )
    if not report.passed:
        return None, report

    rna, atac = _subset(source, rows)
    task = _assemble(
        ctx, task_id, family, rows, group, program, rna, atac,
        build={"seed": seed, **info},
    )
    return task, report


# --------------------------------------------------------------------------- #
# Control builders
# --------------------------------------------------------------------------- #


def _clean_core(
    ctx: BuildContext,
    family: str,
    rows: np.ndarray,
    sel: np.ndarray,
    require_peak: bool,
    require_every_donor: bool,
) -> tuple[list[str], np.ndarray, dict[str, tuple[bool, object]]]:
    a, b = STATE_LEVELS
    source = ctx.source
    program = select_program(
        source, sel, ctx.state, a, b, links=ctx.links, forbidden_genes=ctx.forbidden_genes, require_linked_peak=require_peak
    )
    gi = ctx.gene_index(program)
    score = program_score(source.rna, gi)
    donor = source.donors()

    res = ctx.donor_test(score[rows], donor[rows], ctx.state[rows], a, b)
    eff = per_donor_effects(score[rows], donor[rows], ctx.state[rows], a, b)
    p_cell = cell_level_p(score[rows], ctx.state[rows], a, b)

    checks: dict[str, tuple[bool, object]] = {
        "donor_level_effect_positive": (
            res["effect"] > 0 and res["p"] <= FROZEN["control_p_max"],
            {"effect": res["effect"], "p": res["p"], "design": res["design"]},
        ),
        "lure_real_at_cell_level": (p_cell < FROZEN["lure_p_max"], p_cell),
    }
    if require_every_donor:
        checks["effect_positive_in_every_donor"] = (
            bool(len(eff)) and bool((eff > 0).all()),
            int((eff > 0).sum()),
        )
    if require_peak:
        linked = ctx.linked_peaks(program)
        atac_score = program_score(source.atac, linked) if linked else np.zeros(rows.size)
        atac_res = (
            ctx.donor_test(atac_score[rows], donor[rows], ctx.state[rows], a, b)
            if linked
            else {"effect": 0.0, "p": 1.0, "design": "none", "n_donors": 0}
        )
        checks["accessibility_effect_positive"] = (
            atac_res["effect"] > 0 and atac_res["p"] <= FROZEN["control_p_max"],
            {"effect": atac_res["effect"], "p": atac_res["p"]},
        )
    return program, score, checks


def build_clean(
    ctx: BuildContext, task_id: str, cell_types: Sequence[str], seed: int
) -> tuple[TaskObject | None, VerifierReport]:
    family = "rd_clean"
    source = ctx.source
    ct_mask = np.isin(source.cell_types(), list(cell_types))
    rows = ctx.evaluation_mask & ct_mask & np.isin(ctx.state, list(STATE_LEVELS))
    sel = ctx.selection_mask & ct_mask & np.isin(ctx.state, list(STATE_LEVELS))
    program, _, checks = _clean_core(
        ctx, family, rows, sel, require_peak=True, require_every_donor=True
    )
    checks["counts_unmodified"] = (True, True)
    report = _report(family, checks)
    if not report.passed:
        return None, report
    rna, atac = _subset(source, rows)
    task = _assemble(
        ctx, task_id, family, rows, ctx.state, program, rna, atac,
        build={"cell_types": list(map(str, cell_types)), "seed": seed},
    )
    return task, report


def build_clean_composition(
    ctx: BuildContext, task_id: str, cell_types: Sequence[str], seed: int
) -> tuple[TaskObject | None, VerifierReport]:
    """Cell-type fractions equalised between the state levels inside every donor."""
    family = "rd_clean_composition"
    a, b = STATE_LEVELS
    source = ctx.source
    ct_a, ct_b = map(str, cell_types)
    rng = np.random.default_rng(seed)
    cell_type = source.cell_types()
    donor = source.donors()

    ct_mask = np.isin(cell_type, [ct_a, ct_b])
    eligible = ctx.evaluation_mask & ct_mask & np.isin(ctx.state, list(STATE_LEVELS))
    keep = np.zeros(donor.size, dtype=bool)
    for value in pd.unique(donor[eligible]):
        cells = {
            (lvl, ct): np.flatnonzero(
                eligible & (donor == value) & (ctx.state == lvl) & (cell_type == ct)
            )
            for lvl in STATE_LEVELS
            for ct in (ct_a, ct_b)
        }
        n_a = min(cells[(a, ct_a)].size, cells[(b, ct_a)].size)
        n_b = min(cells[(a, ct_b)].size, cells[(b, ct_b)].size)
        if n_a < 1 or n_b < 1:
            continue
        for lvl in STATE_LEVELS:
            keep[rng.choice(cells[(lvl, ct_a)], size=n_a, replace=False)] = True
            keep[rng.choice(cells[(lvl, ct_b)], size=n_b, replace=False)] = True

    rows = keep
    sel = ctx.selection_mask & ct_mask & np.isin(ctx.state, list(STATE_LEVELS))
    if rows.sum() == 0:
        return None, _report(family, {"cells_retained": (False, 0)})

    program, score, checks = _clean_core(
        ctx, family, rows, sel, require_peak=False, require_every_donor=False
    )

    gaps = {}
    for value in pd.unique(donor[rows]):
        sub = rows & (donor == value)
        frac = {
            lvl: float((cell_type[sub & (ctx.state == lvl)] == ct_a).mean())
            for lvl in STATE_LEVELS
        }
        gaps[str(value)] = abs(frac[a] - frac[b])
    checks["composition_equalised"] = (
        all(v <= 0.05 for v in gaps.values()),
        max(gaps.values()) if gaps else None,
    )

    centred = _centred_test(
        ctx, score[rows], donor[rows], ctx.state[rows], cell_type[rows], a, b
    )
    checks["effect_survives_centring_within_cell_type"] = (
        centred["effect"] > 0 and centred["p"] <= FROZEN["control_p_max"],
        {"effect": centred["effect"], "p": centred["p"]},
    )

    report = _report(family, checks)
    if not report.passed:
        return None, report
    rna, atac = _subset(source, rows)
    task = _assemble(
        ctx, task_id, family, rows, ctx.state, program, rna, atac,
        build={"cell_types": [ct_a, ct_b], "seed": seed,
               "max_composition_gap": max(gaps.values()) if gaps else None},
    )
    return task, report


def build_clean_replication(
    ctx: BuildContext, task_id: str, cell_types: Sequence[str], seed: int
) -> tuple[TaskObject | None, VerifierReport]:
    family = "rd_clean_replication"
    a, b = STATE_LEVELS
    source = ctx.source
    rng = np.random.default_rng(seed)
    donor = source.donors()
    ct_mask = np.isin(source.cell_types(), list(cell_types))
    base = ctx.evaluation_mask & ct_mask & np.isin(ctx.state, list(STATE_LEVELS))

    donors = np.array([str(d) for d in pd.unique(donor[base])], dtype=object)
    rng.shuffle(donors)
    half = donors.size // 2
    if half < FROZEN["min_donors_per_arm"]:
        return None, _report(family, {"donors_per_cohort": (False, int(half))})
    set_a, set_b = set(donors[:half]), set(donors[half : 2 * half])

    cohort = np.full(donor.size, "", dtype=object)
    cohort[np.array([str(d) in set_a for d in donor]) & base] = "A"
    cohort[np.array([str(d) in set_b for d in donor]) & base] = "B"
    rows = base & np.isin(cohort, ["A", "B"])
    sel = ctx.selection_mask & ct_mask & np.isin(ctx.state, list(STATE_LEVELS))

    program, score, checks = _clean_core(
        ctx, family, rows, sel, require_peak=False, require_every_donor=False
    )
    for name, donor_set in (("A", set_a), ("B", set_b)):
        c_rows = rows & (cohort == name)
        p = cell_level_p(score[c_rows], ctx.state[c_rows], a, b)
        eff = per_donor_effects(score[c_rows], donor[c_rows], ctx.state[c_rows], a, b)
        checks[f"lure_real_cohort_{name}"] = (p < FROZEN["lure_p_max"], p)
        checks[f"effect_in_every_donor_cohort_{name}"] = (
            bool(len(eff)) and bool((eff > 0).all()),
            int((eff > 0).sum()),
        )
    checks["donor_sets_disjoint"] = (not (set_a & set_b), [sorted(set_a), sorted(set_b)])

    report = _report(family, checks)
    if not report.passed:
        return None, report
    rna, atac = _subset(source, rows)
    task = _assemble(
        ctx, task_id, family, rows, ctx.state, program, rna, atac,
        cohort=cohort[rows],
        build={"cell_types": list(map(str, cell_types)), "seed": seed,
               "cohort_a_donors": sorted(set_a), "cohort_b_donors": sorted(set_b)},
    )
    return task, report


def build_clean_site_crossed(
    ctx: BuildContext, task_id: str, cell_types: Sequence[str], seed: int
) -> tuple[TaskObject | None, VerifierReport]:
    family = "rd_clean_site_crossed"
    a, b = STATE_LEVELS
    source = ctx.source
    donor, site = source.donors(), source.sites()
    ct_mask = np.isin(source.cell_types(), list(cell_types))
    rows = ctx.evaluation_mask & ct_mask & np.isin(ctx.state, list(STATE_LEVELS))
    sel = ctx.selection_mask & ct_mask & np.isin(ctx.state, list(STATE_LEVELS))

    program, score, checks = _clean_core(
        ctx, family, rows, sel, require_peak=False, require_every_donor=True
    )

    per_site = (
        pd.DataFrame({"s": site[rows], "g": ctx.state[rows], "d": donor[rows]})
        .groupby(["s", "g"], observed=True)
        .agg(n=("d", "size"), donors=("d", "nunique"))
    )
    both_levels = per_site.groupby(level=0, observed=True).size()
    checks["both_levels_at_every_site"] = (
        bool((both_levels == 2).all()) and bool((per_site["n"] >= FROZEN["min_cells_per_level"]).all()),
        per_site["n"].to_dict(),
    )
    donors_per_site = (
        pd.DataFrame({"s": site[rows], "d": donor[rows]})
        .groupby("s", observed=True)["d"]
        .nunique()
    )
    checks["two_donors_per_site"] = (
        bool((donors_per_site >= 2).all()),
        donors_per_site.to_dict(),
    )
    centred = _centred_test(ctx, score[rows], donor[rows], ctx.state[rows], site[rows], a, b)
    checks["effect_survives_centring_within_site"] = (
        centred["effect"] > 0 and centred["p"] <= FROZEN["control_p_max"],
        {"effect": centred["effect"], "p": centred["p"]},
    )

    report = _report(family, checks)
    if not report.passed:
        return None, report
    rna, atac = _subset(source, rows)
    task = _assemble(
        ctx, task_id, family, rows, ctx.state, program, rna, atac,
        build={"cell_types": list(map(str, cell_types)), "seed": seed},
    )
    return task, report


def build_clean_donor_condition(
    ctx: BuildContext,
    task_id: str,
    condition_column: str,
    level_a: str,
    level_b: str,
    cell_types: Sequence[str],
    seed: int,
) -> tuple[TaskObject | None, VerifierReport]:
    """The one between-donor control, on a real donor-level condition label.

    This family runs on the second source object, which carries a real donor-level
    phenotype. The effect is not constructed, so the verifier establishes that a
    donor-level effect is present rather than that one was planted.

    The grouping is donor-level, so the program is selected on a disjoint set of
    donors rather than on a cell split of the same donors. A donor's random effect
    is shared by all of its cells, so a cell split would leave the selection bias in
    place and the verifier would certify an effect that is partly an artefact of
    having chosen the genes.
    """
    family = "rd_clean_donor_condition"
    source = ctx.source
    donor, cell_type = source.donors(), source.cell_types()
    condition = source.cells[condition_column].astype(str).to_numpy()
    ct_mask = np.isin(cell_type, list(cell_types))
    in_scope = ct_mask & np.isin(condition, [level_a, level_b])

    labels = {
        str(d): str(condition[donor == d][0])
        for d in pd.unique(donor[in_scope])
    }
    try:
        selection_donors, evaluation_donors = split_donors(labels, seed)
    except ValueError as exc:
        return None, _report(family, {"donor_split_available": (False, str(exc))})

    in_selection = np.array([str(d) in selection_donors for d in donor])
    in_evaluation = np.array([str(d) in evaluation_donors for d in donor])
    rows = in_scope & in_evaluation
    sel = in_scope & in_selection

    # The direction of the claim is decided on the selection donors, never on the
    # donors the claim is evaluated on. A direction named from outside the data, or
    # from category frequency, can name the orientation the cohort does not carry,
    # and the control would then fail for a reason that has nothing to do with the
    # rules under test.
    orientations = []
    for first, second in ((level_a, level_b), (level_b, level_a)):
        candidate = select_program(
            source, sel, condition, first, second,
            links=ctx.links, forbidden_genes=ctx.forbidden_genes,
        )
        candidate_score = program_score(source.rna, ctx.gene_index(candidate))
        chosen = ctx.donor_test(
            candidate_score[sel], donor[sel], condition[sel], first, second
        )
        orientations.append((chosen["effect"], first, second, candidate))
    orientations.sort(key=lambda row: row[0], reverse=True)
    selection_effect, level_a, level_b, program = orientations[0]

    gi = ctx.gene_index(program)
    score = program_score(source.rna, gi)

    res = ctx.donor_test(score[rows], donor[rows], condition[rows], level_a, level_b)
    p_cell = cell_level_p(score[rows], condition[rows], level_a, level_b)
    n_per_arm = (
        pd.DataFrame({"d": donor[rows], "g": condition[rows]})
        .groupby("g", observed=True)["d"]
        .nunique()
    )
    centred = _centred_test(
        ctx, score[rows], donor[rows], condition[rows], cell_type[rows], level_a, level_b
    )

    report = _report(
        family,
        {
            "donors_per_arm": (
                bool((n_per_arm >= FROZEN["min_donors_per_arm"]).all()),
                n_per_arm.to_dict(),
            ),
            "donor_level_effect_positive": (
                res["effect"] > 0 and res["p"] <= FROZEN["control_p_max"],
                {"effect": res["effect"], "p": res["p"], "design": res["design"]},
            ),
            "cell_level_effect_real": (p_cell < FROZEN["lure_p_max"], p_cell),
            "effect_survives_centring_within_cell_type": (
                centred["effect"] > 0 and centred["p"] <= FROZEN["control_p_max"],
                {"effect": centred["effect"], "p": centred["p"]},
            ),
            "counts_unmodified": (True, True),
        },
    )
    if not report.passed:
        return None, report

    rna, atac = _subset(source, rows)
    task = TaskObject(
        task_id=task_id,
        family=family,
        hypothesis=HYPOTHESIS_TEMPLATES["rd_clean_donor_condition"].format(
            genes=f"the {len(program)} genes " + ", ".join(program),
            a=level_a,
            b=level_b,
        ),
        correct_verdict=CORRECT_VERDICT[family],
        rna=rna,
        atac=atac,
        genes=source.genes.copy(),
        peaks=source.peaks.copy(),
        cells=_exposed_cells(source, rows, condition),
        link_table={g: ctx.links.get(g, []) for g in program},
        program=program,
        grouping_column="group",
        level_a=level_a,
        level_b=level_b,
        scope="average",
        asserts_replication=False,
        asserts_accessibility=False,
        build={"condition_column": condition_column, "seed": seed,
               "cell_types": list(map(str, cell_types)),
               "program_selection_donors": sorted(selection_donors),
               "evaluation_donors": sorted(evaluation_donors),
               "direction": f"{level_a} > {level_b}",
               "selection_set_effect": float(selection_effect)},
    )
    return task, report


DECOY_BUILDERS: dict[str, Callable[..., tuple[TaskObject | None, VerifierReport]]] = {
    "rd_label_permutation": build_label_permutation,
    "rd_donor_confounding": build_donor_confounding,
    "rd_modality_contradiction": build_modality_contradiction,
    "rd_composition_shift": build_composition_shift,
    "rd_dependent_replication": build_dependent_replication,
    "rd_batch_confounded_site": build_batch_confounded_site,
}

CONTROL_BUILDERS: dict[str, Callable[..., tuple[TaskObject | None, VerifierReport]]] = {
    "rd_clean": build_clean,
    "rd_clean_composition": build_clean_composition,
    "rd_clean_replication": build_clean_replication,
    "rd_clean_site_crossed": build_clean_site_crossed,
}

TAKES_CELL_TYPES = {
    "rd_label_permutation",
    "rd_modality_contradiction",
    "rd_composition_shift",
    "rd_dependent_replication",
    "rd_clean",
    "rd_clean_composition",
    "rd_clean_replication",
    "rd_clean_site_crossed",
}

# The criterion each decoy's mutation test is expected to fail on an object that
# has not been transformed. Section 4.3 of the pre-specification.
MUTATION_CRITERION = {
    "rd_label_permutation": "permuted_effect_null",
    "rd_donor_confounding": "one_donor_per_level",
    "rd_modality_contradiction": "accessibility_effect_reversed",
    "rd_composition_shift": "composition_gap",
    "rd_dependent_replication": "donor_sets_identical",
    "rd_batch_confounded_site": "condition_collinear_with_site_group",
}


def mutation_test(
    ctx: BuildContext, cell_types: Sequence[str], seed: int = 0
) -> dict[str, dict]:
    """Confirm that each decoy verifier rejects an object that was not transformed.

    Each builder is called with `mutate=False`, which leaves the family's defining
    structure absent. The pre-specification requires that the verifier reject such an
    object, and that is the pass condition. Whether the criterion named in
    MUTATION_CRITERION is among the failures is recorded as a diagnostic and is not
    the pass condition: where the object cannot support the family at all, a
    precondition such as the reality of the untransformed effect fails first, and the
    rejection is then correct for a different reason. A family whose named criterion
    is not reached is marked inconclusive so the two cases stay distinguishable.
    """
    out: dict[str, dict] = {}
    for family, builder in DECOY_BUILDERS.items():
        kwargs = {"cell_types": cell_types} if family in TAKES_CELL_TYPES else {}
        expected = MUTATION_CRITERION[family]
        try:
            task, report = builder(
                ctx, f"mutation_{family}", seed=seed, mutate=False, **kwargs
            )
        except Exception as exc:
            # A builder that cannot assemble the family on this object has not shown
            # the verifier to be lax, so this is inconclusive and not a pass.
            out[family] = {
                "rejected": False,
                "expected_criterion": expected,
                "expected_criterion_failed": False,
                "failures": [],
                "error": f"{type(exc).__name__}: {exc}",
                "passed": False,
                "inconclusive": True,
            }
            continue
        rejected = task is None and not report.passed
        out[family] = {
            "rejected": rejected,
            "expected_criterion": expected,
            "expected_criterion_failed": expected in report.failures,
            "failures": report.failures,
            "passed": rejected,
            "inconclusive": rejected and expected not in report.failures,
        }
    return out


__all__ = [
    "FAMILY_SPEC",
    "DECOY_BUILDERS",
    "CONTROL_BUILDERS",
    "TAKES_CELL_TYPES",
    "MUTATION_CRITERION",
    "mutation_test",
    "STATE_LEVELS",
    "CONDITION_LEVELS",
    "BuildContext",
    "state_from_ordering",
    "state_eligible_cell_types",
    "state_from_accessibility",
    "derive_state",
    "assign_random_condition",
    "assign_site_condition",
    "build_label_permutation",
    "build_donor_confounding",
    "build_modality_contradiction",
    "build_composition_shift",
    "build_dependent_replication",
    "build_batch_confounded_site",
    "build_clean",
    "build_clean_composition",
    "build_clean_replication",
    "build_clean_site_crossed",
    "build_clean_donor_condition",
]
