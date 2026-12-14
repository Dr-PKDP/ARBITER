"""Hypothesis-evidence graph with dependency accounting and a rule-based tier engine.

The tier is a pure function of the stored evidence. The language model never assigns it.
Two results are one evidence unit when they share any ancestry:
  - one is cell-paired with the other (same nuclei, other modality)
  - one is derived from the other
  - they share a preprocessing lineage
  - their donor sets intersect (same individuals, whatever the assay)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import networkx as nx

from .contracts import enforce
from .schemas import Evidence, Hypothesis, Kind, Role, Status, ToolCard


class LockError(Exception):
    pass


@dataclass
class TierResult:
    hypothesis_id: str
    tier: int
    status: Status
    n_independent_units: int
    families: list[list[str]]
    contradicted: bool
    reasons: list[str] = field(default_factory=list)
    naive_tier: int = 0

    @property
    def naive_overcount(self) -> bool:
        """True when counting every concordant result as independent would have promoted further."""
        return self.naive_tier > self.tier


class _UnionFind:
    def __init__(self, items):
        self.p = {i: i for i in items}

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


class EvidenceGraph:
    def __init__(self, alpha: float = 0.05, min_discovery_tier_for_validation: int = 2):
        self.alpha = alpha
        self.min_discovery_tier_for_validation = min_discovery_tier_for_validation
        self.g = nx.DiGraph()
        self.hypotheses: dict[str, Hypothesis] = {}
        self.evidence: dict[str, Evidence] = {}
        self.rejected_writes: list[dict] = []   # contract violations are kept, never silently dropped

    # -- hypotheses ---------------------------------------------------------------
    def add_hypothesis(self, h: Hypothesis) -> None:
        if h.id in self.hypotheses:
            raise ValueError(f"duplicate hypothesis {h.id}")
        h = h.model_copy(update={"ledger_position": len(self.hypotheses)})
        self.hypotheses[h.id] = h
        self.g.add_node(h.id, kind="hypothesis")

    def set_lock(self, hypothesis_id: str, lock_hash: str) -> None:
        h = self.hypotheses[hypothesis_id]
        if h.lock_hash is not None and h.lock_hash != lock_hash:
            raise LockError("lock hash cannot be changed once written")
        self.hypotheses[hypothesis_id] = h.model_copy(update={"lock_hash": lock_hash})

    # -- evidence -----------------------------------------------------------------
    def add_evidence(self, e: Evidence, card: Optional[ToolCard] = None) -> None:
        if e.id in self.evidence:
            raise ValueError(f"duplicate evidence {e.id}")
        if e.hypothesis_id not in self.hypotheses:
            raise ValueError(f"unknown hypothesis {e.hypothesis_id}")
        for ref in ((e.cell_paired_with,) if e.cell_paired_with else ()) + e.derived_from:
            if ref not in self.evidence:
                raise ValueError(f"{e.id} references unknown evidence {ref}")
        if e.role == Role.VALIDATION and self.hypotheses[e.hypothesis_id].lock_hash is None:
            raise LockError(f"validation evidence {e.id} written before hypothesis {e.hypothesis_id} was locked")
        try:
            enforce(e, card)
        except Exception as exc:
            self.rejected_writes.append({"evidence_id": e.id, "violations": getattr(exc, "violations", [str(exc)])})
            raise
        self.evidence[e.id] = e
        self.g.add_node(e.id, kind="evidence")
        self.g.add_edge(e.id, e.hypothesis_id, relation="supports" if e.supports else "contradicts")
        if e.cell_paired_with:
            self.g.add_edge(e.id, e.cell_paired_with, relation="cell_paired")
        for d in e.derived_from:
            self.g.add_edge(e.id, d, relation="derived_from")

    # -- accounting ---------------------------------------------------------------
    def _for(self, hid: str) -> list[Evidence]:
        return [e for e in self.evidence.values() if e.hypothesis_id == hid]

    def _significant(self, e: Evidence) -> bool:
        return e.fdr is None or e.fdr <= self.alpha

    def families(self, evs: list[Evidence]) -> list[list[str]]:
        """Group evidence into independent-unit families."""
        if not evs:
            return []
        ids = [e.id for e in evs]
        idset = set(ids)
        uf = _UnionFind(ids)
        by_id = {e.id: e for e in evs}
        for e in evs:
            if e.cell_paired_with in idset:
                uf.union(e.id, e.cell_paired_with)
            for d in e.derived_from:
                if d in idset:
                    uf.union(e.id, d)
        for i, a in enumerate(evs):
            for b in evs[i + 1:]:
                if a.preproc_lineage == b.preproc_lineage or (a.donor_set & b.donor_set):
                    uf.union(a.id, b.id)
        groups: dict[str, list[str]] = {}
        for i in ids:
            groups.setdefault(uf.find(i), []).append(i)
        return sorted((sorted(v) for v in groups.values()), key=lambda v: v[0])

    def n_independent_units(self, hid: str) -> int:
        sup = [e for e in self._for(hid) if self._eligible_support(e)]
        return len(self.families(sup))

    def _eligible_support(self, e: Evidence) -> bool:
        return e.supports and e.direction == 1 and e.tissue_matched and self._significant(e)

    def _eligible_contra(self, e: Evidence) -> bool:
        return (not e.supports or e.direction == -1) and e.tissue_matched and self._significant(e)

    # -- tier engine --------------------------------------------------------------
    def assign_tier(self, hid: str) -> TierResult:
        h = self.hypotheses[hid]
        evs = self._for(hid)
        reasons: list[str] = []

        any_support = [e for e in evs if e.supports and e.direction == 1]
        disc = [e for e in evs if e.role == Role.DISCOVERY and self._eligible_support(e)]
        val = [e for e in evs if e.role == Role.VALIDATION and self._eligible_support(e)]
        contra = [e for e in evs if self._eligible_contra(e)]
        contradicted = bool(contra)

        disc_fams = self.families(disc)
        tier = 0
        if any_support:
            tier = 1
        else:
            reasons.append("no supporting evidence")

        # Tier 2: a primary result plus a sensitivity result inside one family
        by_id = {e.id: e for e in disc}
        for fam in disc_fams:
            kinds = {by_id[i].kind for i in fam}
            if Kind.PRIMARY in kinds and Kind.SENSITIVITY in kinds:
                tier = max(tier, 2)
                break
        if tier == 1 and any_support:
            reasons.append("no primary+sensitivity pair inside a single family, or evidence ineligible (FDR, tissue mismatch)")

        # Tier 3: two or more independent families of supporting discovery evidence
        if len(disc_fams) >= 2:
            tier = max(tier, 3)
        elif len(disc) >= 2:
            reasons.append(
                f"{len(disc)} concordant results collapse to {len(disc_fams)} independent unit; Tier 3 needs two"
            )

        # Tier 4: locked, independent-dataset, donor-disjoint validation
        if val:
            if h.lock_hash is None:
                reasons.append("validation evidence present but hypothesis is not locked; ignored")
            elif tier < self.min_discovery_tier_for_validation:
                reasons.append("discovery evidence below the minimum tier for validation to count")
            else:
                disc_donors = set().union(*[e.donor_set for e in disc]) if disc else set()
                disc_datasets = {e.dataset_id for e in disc}
                disc_lineages = {e.preproc_lineage for e in disc}
                ok = [
                    e for e in val
                    if e.dataset_id not in disc_datasets
                    and e.preproc_lineage not in disc_lineages
                    and not (e.donor_set & disc_donors)
                ]
                if ok:
                    tier = max(tier, 4)
                    orth = [e for e in ok if e.kind == Kind.ORTHOGONAL]
                    if orth:
                        tier = 5
                else:
                    reasons.append("validation evidence shares dataset, lineage or donors with discovery; not independent")

        # Contradiction caps the tier: conservative, no resolution mechanism is assumed
        if contradicted and tier > 2:
            reasons.append("eligible contradicting evidence caps the tier at 2")
            tier = 2

        # Status
        if contradicted and tier <= 1:
            status = Status.REJECTED
        elif contradicted:
            status = Status.INCONCLUSIVE
        elif tier >= 3:
            status = Status.SUPPORTED
        else:
            status = Status.INCONCLUSIVE

        result = TierResult(
            hypothesis_id=hid, tier=tier, status=status,
            n_independent_units=len(disc_fams), families=disc_fams,
            contradicted=contradicted, reasons=reasons, naive_tier=self.naive_tier(hid),
        )
        return result

    def naive_tier(self, hid: str) -> int:
        """What a system that counts every concordant result as a confirmation would assign.

        Used for the 'rule engine disabled' comparison and for Fig. 1. It ignores ancestry,
        lock state and contradictions, which is the behaviour the framework exists to prevent.
        """
        evs = self._for(hid)
        sup = [e for e in evs if e.supports and e.direction == 1 and self._significant(e)]
        if not sup:
            return 0
        t = 1
        if len(sup) >= 2:
            t = 2
        if len({e.modality for e in sup}) >= 2 or len(sup) >= 3:
            t = 3
        if any(e.role == Role.VALIDATION for e in sup):
            t = 4
        if any(e.kind == Kind.ORTHOGONAL for e in sup):
            t = 5
        return t

    def ledger(self) -> list[TierResult]:
        """Every hypothesis in generation order, including rejected and inconclusive branches."""
        return [self.assign_tier(h.id) for h in sorted(self.hypotheses.values(), key=lambda x: x.ledger_position)]
