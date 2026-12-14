"""Unit-of-analysis contracts (blueprint 3.5 and 5.9).

Deterministic write-time checks. They run outside the language model, so the agent
cannot talk its way past them.
"""
from __future__ import annotations

from .schemas import Evidence, Kind, ToolCard, Unit

# Interpretations no registered tool may assert unless the evidence is orthogonal/perturbational.
GLOBAL_FORBIDDEN = frozenset({"tf_binding", "causal", "variant_regulates_gene", "mechanistic"})

REPLICATE_LEVEL_CLAIMS = (Unit.DONOR, Unit.SAMPLE)
PSEUDOREPLICATED_UNITS = (Unit.CELL, Unit.SPOT)


class ContractViolation(Exception):
    def __init__(self, evidence_id: str, violations: list[str]):
        self.evidence_id = evidence_id
        self.violations = violations
        super().__init__(f"{evidence_id}: " + "; ".join(violations))


def check_contract(e: Evidence, card: ToolCard | None) -> list[str]:
    v: list[str] = []

    if e.claim_scope in REPLICATE_LEVEL_CLAIMS and e.unit_of_analysis in PSEUDOREPLICATED_UNITS:
        v.append(
            f"pseudo-replication: {e.unit_of_analysis.value}-level analysis cannot support a "
            f"{e.claim_scope.value}-level claim"
        )

    if e.interpretation in GLOBAL_FORBIDDEN and e.kind != Kind.ORTHOGONAL:
        v.append(f"interpretation '{e.interpretation}' requires orthogonal or perturbational evidence")

    if card is not None:
        if e.unit_of_analysis not in card.permitted_units:
            v.append(f"unit '{e.unit_of_analysis.value}' not permitted by tool card '{card.name}'")
        if e.claim_scope not in card.permitted_claim_scopes:
            v.append(f"claim scope '{e.claim_scope.value}' not permitted by tool card '{card.name}'")
        if e.claim_scope in REPLICATE_LEVEL_CLAIMS and e.n_donors < card.min_donors:
            v.append(f"{e.n_donors} donors is below the tool minimum of {card.min_donors}")
        if e.interpretation in card.forbidden_interpretations:
            v.append(f"interpretation '{e.interpretation}' forbidden by tool card '{card.name}'")

    return v


def enforce(e: Evidence, card: ToolCard | None) -> None:
    v = check_contract(e, card)
    if v:
        raise ContractViolation(e.id, v)
