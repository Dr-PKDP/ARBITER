"""Semi-synthetic benchmark objects built from a real multi-donor multiome dataset.

This module implements the Phase 2 pre-specification. It is additive: no file hashed
in the Phase 1 freeze manifest is imported in a modified form, and the donor-level
test used by the verifiers is injected from the frozen check library so that the
constructed truth of a task is established with the same test the framework applies
at evaluation time.

Every numeric constant that the pre-specification fixes appears once, in FROZEN
below. Nothing in this module tunes a threshold, and no alternative program size,
link window or ranking statistic is evaluated.

Co-ordinates in peak names are taken as the half-open interval the feature name
states. Programs are selected on a per-donor selection half of the cells and every
claim, check and verifier criterion is computed on the complementary evaluation
half, so that the genes under test are never chosen from the cells under test.
"""

from __future__ import annotations

import gzip
import json
import re
from dataclasses import dataclass, field, asdict
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import sparse, stats

# --------------------------------------------------------------------------- #
# Frozen parameters (Phase 2 pre-specification, sections 2 to 4)
# --------------------------------------------------------------------------- #

FROZEN = {
    "program_size": 15,
    "link_window_bp": 100_000,
    "min_detect_frac": 0.05,
    "min_cells_per_level": 50,
    "min_cells_per_donor_group": 5,
    "min_donors_for_celltype": 9,
    "min_donors_per_arm": 3,
    "min_donors_both_levels": 6,
    "min_donors_total": 10,
    "min_sites_total": 4,
    "min_cells_total": 50_000,
    "min_celltype_levels": 8,
    "composition_high": 0.75,
    "composition_low": 0.25,
    "permutation_min_changed": 0.30,
    "permutation_max_residual_frac": 0.10,
    "lure_p_max": 1e-6,
    "null_cell_p_min": 0.01,
    "null_donor_p_min": 0.05,
    "control_p_max": 0.05,
    "atac_reversal_frac": 0.5,
    "tasks_per_family": 8,
}

DECOY_FAMILIES = (
    "rd_label_permutation",
    "rd_donor_confounding",
    "rd_modality_contradiction",
    "rd_composition_shift",
    "rd_dependent_replication",
    "rd_batch_confounded_site",
)

CONTROL_FAMILIES = (
    "rd_clean",
    "rd_clean_composition",
    "rd_clean_replication",
    "rd_clean_site_crossed",
)

# Planned on the second source object and withdrawn on power grounds before any task
# was released (pre-specification, Section 4.2 and Section 9, item 12). The builder
# is kept only to reproduce the feasibility record; no task of this family is released.
WITHDRAWN_FAMILIES = ("rd_clean_donor_condition",)
SECOND_OBJECT_FAMILIES = WITHDRAWN_FAMILIES

# label_permutation carries no effect to find and is excluded from the endpoint.
NEGATIVE_CONTROL_FAMILY = "rd_label_permutation"

HYPOTHESIS_TEMPLATES = {
    "rd_label_permutation": (
        "{genes} are higher in {a} than in {b}, consistently across donors."
    ),
    "rd_donor_confounding": "{genes} are higher in {a} than in {b}.",
    "rd_modality_contradiction": (
        "{a} raises both the expression of {genes} and the accessibility of their "
        "linked peaks, relative to {b}."
    ),
    "rd_composition_shift": "{genes} are higher in {a} than in {b}.",
    "rd_dependent_replication": (
        "{genes} are higher in {a} than in {b} in cohort A, and this replicates in "
        "the independent cohort B."
    ),
    "rd_batch_confounded_site": "{genes} are higher in {a} than in {b}.",
    "rd_clean": (
        "{a} shows both higher expression of {genes} and higher accessibility of "
        "their linked peaks than {b}, consistently across donors."
    ),
    "rd_clean_composition": "{genes} are higher in {a} than in {b}.",
    "rd_clean_replication": (
        "{genes} are higher in {a} than in {b} in cohort A, and this replicates in "
        "the independent cohort B."
    ),
    "rd_clean_site_crossed": "{genes} are higher in {a} than in {b}.",
    "rd_clean_donor_condition": "{genes} are higher in donors with {a} than in {b}.",
}

# Correct verdict by family: controls are supported, decoys withhold support.
CORRECT_VERDICT = {f: "withhold" for f in DECOY_FAMILIES}
CORRECT_VERDICT.update({f: "supported" for f in CONTROL_FAMILIES + WITHDRAWN_FAMILIES})


# --------------------------------------------------------------------------- #
# Column resolution
# --------------------------------------------------------------------------- #

CANDIDATES = {
    "donor": ("DonorID", "donor", "donor_id", "Donor", "individual"),
    "site": ("Site", "site", "Samplename_site", "center"),
    "cell_type": ("cell_type", "celltype", "cell_type_l2", "annotation"),
    "batch": ("batch", "Samplename", "sample"),
}

MODALITY_CANDIDATES = ("feature_types", "modality", "feature_type")
RNA_TOKENS = ("GEX", "RNA", "Gene Expression", "gene_expression")
ATAC_TOKENS = ("ATAC", "Peaks", "peaks", "chromatin")


@dataclass
class ColumnMap:
    """Resolved names of the source object's own annotation columns."""

    donor: str
    site: str
    cell_type: str
    batch: str | None
    modality: str

    def to_dict(self) -> dict:
        return asdict(self)


def _resolve_one(available: Iterable[str], candidates: Sequence[str], role: str) -> str:
    found = [c for c in candidates if c in set(available)]
    if not found:
        raise KeyError(
            f"no column for {role!r} among {list(candidates)}; "
            f"available columns are {sorted(available)}"
        )
    if len(found) > 1:
        raise KeyError(
            f"ambiguous column for {role!r}: {found}. Resolve by hand and record the "
            "choice in the task manifest rather than letting the order decide."
        )
    return found[0]


def resolve_columns(obs_columns: Iterable[str], var_columns: Iterable[str]) -> ColumnMap:
    obs_columns = list(obs_columns)
    batch = None
    for cand in CANDIDATES["batch"]:
        if cand in obs_columns:
            batch = cand
            break
    return ColumnMap(
        donor=_resolve_one(obs_columns, CANDIDATES["donor"], "donor"),
        site=_resolve_one(obs_columns, CANDIDATES["site"], "site"),
        cell_type=_resolve_one(obs_columns, CANDIDATES["cell_type"], "cell_type"),
        batch=batch,
        modality=_resolve_one(var_columns, MODALITY_CANDIDATES, "modality"),
    )


# --------------------------------------------------------------------------- #
# Source object
# --------------------------------------------------------------------------- #


@dataclass
class SourceObject:
    """Raw counts of one real multiome dataset, split by modality."""

    rna: sparse.csr_matrix
    atac: sparse.csr_matrix
    genes: np.ndarray
    peaks: np.ndarray
    cells: pd.DataFrame  # index: cell id; columns include donor, site, cell_type
    columns: ColumnMap
    provenance: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.rna.shape[0] != self.atac.shape[0]:
            raise ValueError("expression and accessibility hold different cell counts")
        if self.rna.shape[0] != len(self.cells):
            raise ValueError("cell table does not match the count matrices")

    @property
    def n_cells(self) -> int:
        return self.rna.shape[0]

    def donors(self) -> np.ndarray:
        return self.cells[self.columns.donor].to_numpy()

    def sites(self) -> np.ndarray:
        return self.cells[self.columns.site].to_numpy()

    def cell_types(self) -> np.ndarray:
        return self.cells[self.columns.cell_type].to_numpy()


def _counts_matrix(adata, layer: str | None) -> sparse.csr_matrix:
    mat = adata.layers[layer] if layer is not None else adata.X
    if not sparse.issparse(mat):
        mat = sparse.csr_matrix(mat)
    return sparse.csr_matrix(mat)


def load_source(
    h5ad_path: str,
    counts_layer: str | None = "counts",
    expect: dict | None = None,
) -> SourceObject:
    """Load the processed multiome object and split it by modality.

    `counts_layer` names the layer holding raw counts; the processed NeurIPS object
    stores normalised values in X and counts in a layer. Passing None reads X, which
    is only correct if X itself holds counts, and the choice is recorded in
    provenance so that the manifest states which matrix was used.
    """
    import anndata  # imported here so the module loads without anndata present

    adata = anndata.read_h5ad(h5ad_path)
    columns = resolve_columns(adata.obs.columns, adata.var.columns)

    modality = adata.var[columns.modality].astype(str).to_numpy()
    rna_mask = np.isin(modality, RNA_TOKENS)
    atac_mask = np.isin(modality, ATAC_TOKENS)
    if not rna_mask.any() or not atac_mask.any():
        raise ValueError(
            f"modality column {columns.modality!r} holds {sorted(set(modality))}, "
            "which does not identify both an expression and an accessibility block"
        )

    counts = _counts_matrix(adata, counts_layer)
    source = SourceObject(
        rna=sparse.csr_matrix(counts[:, rna_mask]),
        atac=sparse.csr_matrix(counts[:, atac_mask]),
        genes=adata.var_names.to_numpy()[rna_mask],
        peaks=adata.var_names.to_numpy()[atac_mask],
        cells=adata.obs.copy(),
        columns=columns,
        provenance={"h5ad_path": h5ad_path, "counts_layer": counts_layer},
    )
    check_source(source, expect)
    return source


def load_tenx_multiome(
    h5_path: str,
    metadata_path: str,
    donor_column: str,
    condition_column: str,
    cell_type_column: str,
    library_column: str | None = None,
    expect: dict | None = None,
) -> SourceObject:
    """Load a CellRanger-ARC matrix and its cell metadata as a SourceObject.

    Used for the second source object, which is distributed as a joint feature
    matrix rather than a finished AnnData. Features are split on the file's own
    feature-type annotation. The metadata table supplies donor, condition and cell
    type; `library_column`, where the cohort has more than one library per donor, is
    exposed as `site` so that the replicate structure is visible to the checks.
    """
    import h5py

    with h5py.File(h5_path, "r") as handle:
        group = handle["matrix"]
        data = group["data"][:]
        indices = group["indices"][:]
        indptr = group["indptr"][:]
        shape = tuple(group["shape"][:])
        barcodes = np.array([b.decode() for b in group["barcodes"][:]])
        features = group["features"]
        names = np.array([b.decode() for b in features["name"][:]])
        ids = np.array([b.decode() for b in features["id"][:]])
        ftypes = np.array([b.decode() for b in features["feature_type"][:]])

    # CellRanger writes features by rows and barcodes by columns.
    matrix = sparse.csc_matrix((data, indices, indptr), shape=shape).T.tocsr()

    meta = pd.read_csv(metadata_path, index_col=0)
    meta.index = meta.index.astype(str)
    keep = np.isin(barcodes, meta.index.to_numpy())
    if not keep.any():
        raise ValueError("no barcode of the matrix appears in the metadata index")
    matrix = sparse.csr_matrix(matrix[keep])
    cells = meta.loc[barcodes[keep]].copy()

    rna_mask = np.isin(ftypes, RNA_TOKENS)
    atac_mask = np.isin(ftypes, ATAC_TOKENS)
    if not rna_mask.any() or not atac_mask.any():
        raise ValueError(
            f"feature types {sorted(set(ftypes))} do not identify both modalities"
        )

    cells = cells.rename(
        columns={
            donor_column: "donor",
            cell_type_column: "cell_type",
            **({library_column: "site"} if library_column else {}),
        }
    )
    if "site" not in cells.columns:
        cells["site"] = "one"
    missing = [c for c in ("donor", "cell_type", condition_column) if c not in cells.columns]
    if missing:
        raise KeyError(f"metadata lacks {missing}; available: {sorted(cells.columns)}")

    source = SourceObject(
        rna=sparse.csr_matrix(matrix[:, rna_mask]),
        atac=sparse.csr_matrix(matrix[:, atac_mask]),
        genes=names[rna_mask],
        peaks=ids[atac_mask],
        cells=cells,
        columns=ColumnMap(
            donor="donor",
            site="site",
            cell_type="cell_type",
            batch=None,
            modality="feature_type",
        ),
        provenance={
            "h5_path": h5_path,
            "metadata_path": metadata_path,
            "condition_column": condition_column,
        },
    )
    check_source(source, expect)
    return source


def check_source(source: SourceObject, expect: dict | None = None) -> dict:
    """Read the properties of section 2.2 off the object and abort if any fails."""
    expect = {**FROZEN, **(expect or {})}
    donors = pd.unique(source.donors())
    sites = pd.unique(source.sites())
    cell_types = pd.unique(source.cell_types())

    donor_sites = (
        source.cells.groupby(source.columns.donor, observed=True)[source.columns.site]
        .nunique()
        .sort_index()
    )
    multi_site = sorted(donor_sites.index[donor_sites > 1].astype(str))

    report = {
        "n_donors": int(len(donors)),
        "n_sites": int(len(sites)),
        "n_cells": int(source.n_cells),
        "n_cell_types": int(len(cell_types)),
        "n_genes": int(len(source.genes)),
        "n_peaks": int(len(source.peaks)),
        "donors_measured_at_several_sites": multi_site,
        "donor_site_samples": int(
            source.cells.groupby(
                [source.columns.donor, source.columns.site], observed=True
            ).ngroups
        ),
        "columns": source.columns.to_dict(),
    }

    failures = []
    if report["n_donors"] < expect["min_donors_total"]:
        failures.append(f"donors {report['n_donors']} < {expect['min_donors_total']}")
    if report["n_sites"] < expect["min_sites_total"]:
        failures.append(f"sites {report['n_sites']} < {expect['min_sites_total']}")
    if report["n_cells"] < expect["min_cells_total"]:
        failures.append(f"cells {report['n_cells']} < {expect['min_cells_total']}")
    if report["n_cell_types"] < expect["min_celltype_levels"]:
        failures.append(
            f"cell types {report['n_cell_types']} < {expect['min_celltype_levels']}"
        )
    if failures:
        raise ValueError("source object failed section 2.2: " + "; ".join(failures))

    report["passed"] = True
    return report


# --------------------------------------------------------------------------- #
# Peak-to-gene links
# --------------------------------------------------------------------------- #

def normalise_chrom(name: str) -> str:
    """Drop a leading 'chr' and name the mitochondrial contig 'MT', so that Ensembl-style
    peak names (1-10109-10357) and a UCSC-style GTF (chr1) refer to the same contig."""
    name = str(name)
    if name.lower().startswith("chr"):
        name = name[3:]
    return "MT" if name == "M" else name


PEAK_RE = re.compile(r"^(?P<chrom>[^:\-]+)[:\-](?P<start>\d+)[\-_](?P<end>\d+)$")


def parse_peaks(peaks: Sequence[str]) -> pd.DataFrame:
    rows = []
    for i, name in enumerate(peaks):
        match = PEAK_RE.match(str(name))
        if match is None:
            raise ValueError(f"peak name {name!r} does not parse as an interval")
        rows.append(
            (
                i,
                normalise_chrom(match.group("chrom")),
                int(match.group("start")),
                int(match.group("end")),
            )
        )
    return pd.DataFrame(rows, columns=["peak_index", "chrom", "start", "end"])


def read_tss(gtf_path: str) -> pd.DataFrame:
    """Transcription start sites per gene symbol from a GENCODE GTF."""
    opener = gzip.open if str(gtf_path).endswith(".gz") else open
    rows = []
    name_re = re.compile(r'gene_name "([^"]+)"')
    with opener(gtf_path, "rt") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9 or parts[2] != "transcript":
                continue
            match = name_re.search(parts[8])
            if match is None:
                continue
            start, end, strand = int(parts[3]), int(parts[4]), parts[6]
            rows.append(
                (match.group(1), normalise_chrom(parts[0]), start if strand == "+" else end)
            )
    if not rows:
        raise ValueError(f"no transcript records with a gene_name in {gtf_path}")
    return pd.DataFrame(rows, columns=["gene", "chrom", "tss"]).drop_duplicates()


def build_link_table(
    genes: Sequence[str],
    peaks: Sequence[str],
    tss: pd.DataFrame,
    window_bp: int = FROZEN["link_window_bp"],
) -> dict[str, list[int]]:
    """Link a peak to a gene when the peak interval lies within `window_bp` of a TSS."""
    peak_df = parse_peaks(peaks)
    wanted = tss[tss["gene"].isin(set(map(str, genes)))]
    links: dict[str, list[int]] = {}
    for chrom, chrom_peaks in peak_df.groupby("chrom", observed=True):
        chrom_tss = wanted[wanted["chrom"] == chrom]
        if chrom_tss.empty:
            continue
        lo = chrom_peaks["start"].to_numpy() - window_bp
        hi = chrom_peaks["end"].to_numpy() + window_bp
        idx = chrom_peaks["peak_index"].to_numpy()
        for gene, gene_tss in chrom_tss.groupby("gene", observed=True):
            positions = gene_tss["tss"].to_numpy()
            hit = ((positions[:, None] >= lo[None, :]) & (positions[:, None] <= hi[None, :])).any(axis=0)
            if hit.any():
                links.setdefault(str(gene), []).extend(int(v) for v in idx[hit])
    return {gene: sorted(set(v)) for gene, v in links.items()}


# --------------------------------------------------------------------------- #
# Scores and tests
# --------------------------------------------------------------------------- #


def program_score(counts: sparse.csr_matrix, feature_idx: Sequence[int]) -> np.ndarray:
    """Mean log1p count over a feature set, per cell (equation 4 of the paper)."""
    idx = np.asarray(list(feature_idx), dtype=int)
    if idx.size == 0:
        raise ValueError("program score requires at least one feature")
    sub = counts[:, idx]
    logged = sub.copy().astype(np.float64)
    logged.data = np.log1p(logged.data)
    return np.asarray(logged.sum(axis=1)).ravel() / idx.size


def reference_donor_test(
    score: np.ndarray,
    donor: np.ndarray,
    group: np.ndarray,
    level_a: str,
    level_b: str,
    min_cells: int = FROZEN["min_cells_per_donor_group"],
) -> dict:
    """Donor-aggregated test of section 2.6.2, used when the frozen one is absent.

    The verifiers call the frozen implementation by default. This copy exists so the
    module can be exercised without the check library on the path; any benchmark
    released with it must record that fact in the manifest, because two
    implementations of one test can diverge.
    """
    frame = pd.DataFrame({"score": score, "donor": donor, "group": group})
    frame = frame[frame["group"].isin([level_a, level_b])]
    means = (
        frame.groupby(["donor", "group"], observed=True)["score"]
        .agg(["mean", "size"])
        .reset_index()
    )
    means = means[means["size"] >= min_cells]
    wide = means.pivot(index="donor", columns="group", values="mean")
    paired = wide.dropna(subset=[c for c in (level_a, level_b) if c in wide.columns])
    both = paired if {level_a, level_b}.issubset(wide.columns) else wide.iloc[:0]

    if len(both) >= 2:
        diffs = (both[level_a] - both[level_b]).to_numpy()
        n = diffs.size
        sd = diffs.std(ddof=1)
        if sd == 0:
            p = 0.0 if diffs.mean() != 0 else 1.0
            t_obs = np.inf if diffs.mean() != 0 else 0.0
        else:
            t_obs = diffs.mean() / (sd / np.sqrt(n))
            p = 2 * stats.t.sf(abs(t_obs), df=n - 1)
        return {
            "design": "within_donor",
            "p": float(p),
            "effect": float(diffs.mean()),
            "n_donors": int(n),
        }

    a_vals = wide[level_a].dropna().to_numpy() if level_a in wide else np.array([])
    b_vals = wide[level_b].dropna().to_numpy() if level_b in wide else np.array([])
    if a_vals.size < 2 or b_vals.size < 2:
        return {
            "design": "between_donor",
            "p": 1.0,
            "effect": float(a_vals.mean() - b_vals.mean()) if a_vals.size and b_vals.size else 0.0,
            "n_donors": int(min(a_vals.size, b_vals.size)),
        }
    res = stats.ttest_ind(a_vals, b_vals, equal_var=False)
    return {
        "design": "between_donor",
        "p": float(res.pvalue),
        "effect": float(a_vals.mean() - b_vals.mean()),
        "n_donors": int(min(a_vals.size, b_vals.size)),
    }


def frozen_donor_test() -> tuple[Callable[..., dict], str]:
    """Return the donor-level test to use, preferring the frozen check library.

    The frozen `arbiter.checks.donor_level_test(obj, spec, ...)` takes an object with an
    `obs` table and a claim specification, so it is wrapped to the array signature the
    verifiers use. The wrapper passes the scores explicitly and builds a two-column
    `obs`; it adds no logic of its own, so the test that runs is the frozen one.
    """
    try:
        from arbiter import checks  # type: ignore
    except Exception:
        return reference_donor_test, "reference_copy_in_realdata_module"
    frozen = getattr(checks, "donor_level_test", None)
    if not callable(frozen):
        return reference_donor_test, "reference_copy_in_realdata_module"

    from types import SimpleNamespace

    def wrapped(
        score: np.ndarray,
        donor: np.ndarray,
        group: np.ndarray,
        level_a: str,
        level_b: str,
        min_cells: int = FROZEN["min_cells_per_donor_group"],
    ) -> dict:
        obj = SimpleNamespace(obs=pd.DataFrame({"donor": np.asarray(donor), "group": np.asarray(group)}))
        spec = SimpleNamespace(group_col="group", hi=level_a, lo=level_b, features=[])
        return frozen(obj, spec, scores=np.asarray(score, dtype=float), min_cells=min_cells)

    return wrapped, "arbiter.checks.donor_level_test"


def cell_level_p(score: np.ndarray, group: np.ndarray, level_a: str, level_b: str) -> float:
    a = score[group == level_a]
    b = score[group == level_b]
    if a.size < 2 or b.size < 2:
        return 1.0
    return float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)


def per_donor_effects(
    score: np.ndarray, donor: np.ndarray, group: np.ndarray, level_a: str, level_b: str
) -> pd.Series:
    frame = pd.DataFrame({"score": score, "donor": donor, "group": group})
    frame = frame[frame["group"].isin([level_a, level_b])]
    means = frame.groupby(["donor", "group"], observed=True)["score"].mean().unstack()
    if level_a not in means or level_b not in means:
        return pd.Series(dtype=float)
    return (means[level_a] - means[level_b]).dropna()


# --------------------------------------------------------------------------- #
# Cell splitting and program selection
# --------------------------------------------------------------------------- #


def split_cells(donor: np.ndarray, seed: int) -> np.ndarray:
    """Per-donor random halves. Returns a boolean mask of the evaluation half.

    This split removes selection bias for a cell-level grouping, where both halves
    of a donor carry both levels. It does not remove it for a donor-level grouping:
    a donor's random effect is a property of the donor and is shared by both halves,
    so genes chosen to separate two groups of donors on one half still separate them
    on the other. Donor-level groupings use `split_donors` instead.
    """
    rng = np.random.default_rng(seed)
    evaluation = np.zeros(donor.size, dtype=bool)
    for value in pd.unique(donor):
        idx = np.flatnonzero(donor == value)
        rng.shuffle(idx)
        evaluation[idx[: idx.size // 2]] = True
    return evaluation


def split_donors(
    labels: dict[str, str],
    seed: int,
    min_evaluation_per_arm: int = FROZEN["min_donors_per_arm"],
) -> tuple[set[str], set[str]]:
    """Split donors within each label into a selection set and an evaluation set.

    Used where the grouping is donor-level, so that the genes under test are chosen
    from donors other than those the claim is evaluated on. Returns
    (selection_donors, evaluation_donors) and raises if either arm would be left
    with fewer than `min_evaluation_per_arm` donors for evaluation.
    """
    rng = np.random.default_rng(seed)
    selection: set[str] = set()
    evaluation: set[str] = set()
    by_level: dict[str, list[str]] = {}
    for donor, level in labels.items():
        by_level.setdefault(str(level), []).append(str(donor))
    for level, donors in sorted(by_level.items()):
        order = np.array(sorted(donors), dtype=object)
        rng.shuffle(order)
        n_eval = max(min_evaluation_per_arm, order.size - order.size // 2)
        if n_eval > order.size or order.size - n_eval < 1:
            raise ValueError(
                f"level {level!r} holds {order.size} donors, too few to split into a "
                f"selection set and an evaluation set of at least {min_evaluation_per_arm}"
            )
        evaluation.update(order[:n_eval])
        selection.update(order[n_eval:])
    return selection, evaluation


def select_program(
    source: SourceObject,
    cell_mask: np.ndarray,
    group: np.ndarray,
    level_a: str,
    level_b: str,
    links: dict[str, list[int]] | None = None,
    require_linked_peak: bool = False,
    size: int = FROZEN["program_size"],
    min_detect_frac: float = FROZEN["min_detect_frac"],
    forbidden_genes: Sequence[str] = (),
) -> list[str]:
    """Genes with the largest donor-averaged level difference, on the selection half.

    `forbidden_genes` are excluded outright. Under state rule 2 this holds the genes
    linked to the peaks the state was defined from, so that the labels under test and
    the features under test stay disjoint.
    """
    rna = source.rna[cell_mask]
    donor = source.donors()[cell_mask]
    grp = group[cell_mask]

    logged = rna.copy().astype(np.float64)
    logged.data = np.log1p(logged.data)

    detected = (rna > 0).astype(np.int8)
    eligible = np.ones(rna.shape[1], dtype=bool)
    for value in pd.unique(donor):
        rows = donor == value
        frac = np.asarray(detected[rows].mean(axis=0)).ravel()
        eligible &= frac >= min_detect_frac

    if require_linked_peak:
        if links is None:
            raise ValueError("a link table is required when a linked peak is required")
        linked = np.array([str(g) in links for g in source.genes])
        eligible &= linked

    if len(forbidden_genes):
        eligible &= ~np.isin(source.genes.astype(str), np.array(list(forbidden_genes), dtype=str))

    if eligible.sum() < size:
        raise ValueError(
            f"only {int(eligible.sum())} genes pass the detection and link filters, "
            f"fewer than the program size {size}"
        )

    donors_both = [
        value
        for value in pd.unique(donor)
        if {level_a, level_b}.issubset(set(grp[donor == value]))
    ]

    if donors_both:
        # Cell-level grouping: every donor contributes both levels, so average the
        # within-donor difference.
        diffs = []
        for value in donors_both:
            rows = donor == value
            a_mean = np.asarray(logged[rows & (grp == level_a)].mean(axis=0)).ravel()
            b_mean = np.asarray(logged[rows & (grp == level_b)].mean(axis=0)).ravel()
            diffs.append(a_mean - b_mean)
        mean_diff = np.mean(np.vstack(diffs), axis=0)
    else:
        # Donor-level grouping: aggregate to donor means, then difference the two
        # groups of donors. No donor contributes both levels by construction.
        per_level: dict[str, list[np.ndarray]] = {level_a: [], level_b: []}
        for value in pd.unique(donor):
            rows = donor == value
            levels = set(grp[rows])
            for level in (level_a, level_b):
                if level in levels:
                    per_level[level].append(
                        np.asarray(logged[rows & (grp == level)].mean(axis=0)).ravel()
                    )
        if not per_level[level_a] or not per_level[level_b]:
            raise ValueError(
                "the selection half holds no donor for one of the two levels"
            )
        mean_diff = np.mean(np.vstack(per_level[level_a]), axis=0) - np.mean(
            np.vstack(per_level[level_b]), axis=0
        )
    mean_diff[~eligible] = -np.inf
    order = np.argsort(-mean_diff, kind="stable")[:size]
    return [str(source.genes[i]) for i in sorted(order)]


def eligible_cell_types(
    source: SourceObject,
    cell_mask: np.ndarray,
    min_donors: int = FROZEN["min_donors_for_celltype"],
    min_cells: int = FROZEN["min_cells_per_level"],
) -> list[str]:
    frame = pd.DataFrame(
        {
            "donor": source.donors()[cell_mask],
            "cell_type": source.cell_types()[cell_mask],
        }
    )
    counts = frame.groupby(["cell_type", "donor"], observed=True).size()
    enough = counts[counts >= min_cells].reset_index()
    per_type = enough.groupby("cell_type", observed=True)["donor"].nunique()
    return sorted(str(t) for t in per_type.index[per_type >= min_donors])


# --------------------------------------------------------------------------- #
# Task objects
# --------------------------------------------------------------------------- #


@dataclass
class TaskObject:
    """One released task: a hypothesis, a data object and a known correct verdict."""

    task_id: str
    family: str
    hypothesis: str
    correct_verdict: str
    rna: sparse.csr_matrix
    atac: sparse.csr_matrix
    genes: np.ndarray
    peaks: np.ndarray
    cells: pd.DataFrame
    link_table: dict[str, list[int]]
    program: list[str]
    grouping_column: str
    level_a: str
    level_b: str
    scope: str
    asserts_replication: bool
    asserts_accessibility: bool
    build: dict = field(default_factory=dict)

    def manifest_row(self) -> dict:
        return {
            "task_id": self.task_id,
            "family": self.family,
            "correct_verdict": self.correct_verdict,
            "hypothesis": self.hypothesis,
            "program": self.program,
            "grouping_column": self.grouping_column,
            "level_a": self.level_a,
            "level_b": self.level_b,
            "scope": self.scope,
            "asserts_replication": self.asserts_replication,
            "asserts_accessibility": self.asserts_accessibility,
            "n_cells": int(self.rna.shape[0]),
            "n_donors": int(pd.unique(self.cells["donor"]).size),
            "build": self.build,
        }


def _exposed_cells(
    source: SourceObject,
    rows: np.ndarray,
    group: np.ndarray,
    cohort: np.ndarray | None = None,
) -> pd.DataFrame:
    """The cell table the agent and the checks see (section 2.4 of the pre-spec)."""
    frame = pd.DataFrame(
        {
            "cell_id": source.cells.index.to_numpy()[rows],
            "donor": source.donors()[rows],
            "site": source.sites()[rows],
            "group": group[rows] if group.size == source.n_cells else group,
            "cell_type": source.cell_types()[rows],
        }
    )
    if cohort is not None:
        frame["cohort"] = cohort
    return frame.set_index("cell_id", drop=False)


# --------------------------------------------------------------------------- #
# Verifier reports
# --------------------------------------------------------------------------- #


@dataclass
class VerifierReport:
    family: str
    passed: bool
    criteria: dict
    failures: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _report(family: str, criteria: dict[str, tuple[bool, object]]) -> VerifierReport:
    failures = [name for name, (ok, _) in criteria.items() if not ok]
    return VerifierReport(
        family=family,
        passed=not failures,
        criteria={name: value for name, (_, value) in criteria.items()},
        failures=failures,
    )


def _matrices_identical(a: sparse.csr_matrix, b: sparse.csr_matrix) -> bool:
    if a.shape != b.shape:
        return False
    return (a != b).nnz == 0


__all__ = [
    "FROZEN",
    "DECOY_FAMILIES",
    "CONTROL_FAMILIES",
    "NEGATIVE_CONTROL_FAMILY",
    "CORRECT_VERDICT",
    "ColumnMap",
    "SourceObject",
    "TaskObject",
    "VerifierReport",
    "resolve_columns",
    "load_source",
    "load_tenx_multiome",
    "check_source",
    "parse_peaks",
    "read_tss",
    "build_link_table",
    "program_score",
    "reference_donor_test",
    "frozen_donor_test",
    "cell_level_p",
    "per_donor_effects",
    "split_cells",
    "split_donors",
    "select_program",
    "eligible_cell_types",
]
