"""Typed objects for hypotheses, evidence and tool cards (blueprint sections 3.3-3.5)."""
from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Modality(str, Enum):
    RNA = "RNA"
    ATAC = "ATAC"
    PROTEIN = "PROTEIN"
    SPATIAL = "SPATIAL"
    GENETICS = "GENETICS"


class Unit(str, Enum):
    CELL = "cell"
    DONOR = "donor"
    SAMPLE = "sample"
    SPOT = "spot"
    PEAK = "peak"
    GENE = "gene"
    LOCUS = "locus"


class Role(str, Enum):
    DISCOVERY = "discovery"
    VALIDATION = "validation"


class Kind(str, Enum):
    PRIMARY = "primary"            # first analysis of an object
    SENSITIVITY = "sensitivity"    # leave-one-donor-out, QC-threshold, permutation, etc.
    ORTHOGONAL = "orthogonal"      # perturbational or independent assay (Tier 5 only)


class Status(str, Enum):
    PROPOSED = "proposed"
    TESTING = "testing"
    SUPPORTED = "supported"
    REJECTED = "rejected"
    INCONCLUSIVE = "inconclusive"


class Evidence(BaseModel):
    """One analysis result with the ancestry needed to decide whether it duplicates another."""
    model_config = ConfigDict(frozen=True)

    id: str
    hypothesis_id: str
    dataset_id: str
    donor_set: frozenset[str]
    preproc_lineage: str                      # hash of the preprocessing DAG
    modality: Modality
    role: Role = Role.DISCOVERY
    kind: Kind = Kind.PRIMARY
    cell_paired_with: Optional[str] = None    # id of evidence from the same nuclei, other modality
    derived_from: tuple[str, ...] = ()        # ids of evidence this result was computed from
    unit_of_analysis: Unit
    claim_scope: Unit = Unit.DONOR            # level at which the claim is made
    n_donors: int = 0
    direction: int = 0                        # +1 supports predicted direction, -1 opposes, 0 none
    effect_size: Optional[float] = None
    ci_low: Optional[float] = None
    ci_high: Optional[float] = None
    fdr: Optional[float] = None
    interpretation: str = "association"       # e.g. association, motif_enrichment, tf_binding, causal
    tissue_matched: bool = True
    supports: bool = True                     # False = contradicting evidence
    tool: str = ""
    provenance: dict = Field(default_factory=dict)

    @field_validator("direction")
    @classmethod
    def _dir(cls, v: int) -> int:
        if v not in (-1, 0, 1):
            raise ValueError("direction must be -1, 0 or 1")
        return v


class Hypothesis(BaseModel):
    id: str
    question: str
    claim: str
    entities: list[str] = Field(default_factory=list)
    predicted_direction: int = 1
    competing_explanations: list[str] = Field(default_factory=list)
    falsification_tests: list[str] = Field(default_factory=list)
    discovery_datasets: list[str] = Field(default_factory=list)
    locked_validation: list[str] = Field(default_factory=list)
    transport_rule: str = ""
    lock_hash: Optional[str] = None
    status: Status = Status.PROPOSED
    ledger_position: int = -1


class ToolCard(BaseModel):
    """Contract a registered tool makes about the evidence it can produce (blueprint 3.5)."""
    name: str
    version: str
    permitted_units: list[Unit]
    permitted_claim_scopes: list[Unit] = Field(default_factory=lambda: [Unit.DONOR])
    min_donors: int = 0
    forbidden_interpretations: list[str] = Field(default_factory=list)
    multiple_testing_family: str = ""
    failure_modes: list[str] = Field(default_factory=list)
