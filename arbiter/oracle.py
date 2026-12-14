"""Framework-only oracle: ClaimSpec -> mandatory checks -> evidence graph -> tier -> verdict. No language model.

It is an UPPER BOUND on what the deterministic layer can do given a correct claim translation. It must not be
presented as a system; it shows what B5's framework contributes, and what the model must still get right.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import checks as C
from .claims import ClaimSpec, parse_hypothesis
from .contracts import ContractViolation
from .evidence_graph import EvidenceGraph
from .schemas import Evidence, Hypothesis, Kind, Modality, Role, Status, ToolCard, Unit

CARD = ToolCard(name="donor_level_test", version="1", permitted_units=[Unit.DONOR], permitted_claim_scopes=[Unit.DONOR],
                min_donors=C.MIN_DONORS)


@dataclass
class OracleResult:
    verdict: str                     # supported | rejected | inconclusive
    tier: int
    n_independent_units: int
    required_tier: int
    reasons: list = field(default_factory=list)
    contract_violations: list = field(default_factory=list)
    naive_tier: int = 0


def _direction(res: dict, scope: str) -> int:
    if res["p"] <= C.ALPHA and res["effect"] > 0 and (scope != "every_donor" or res["consistent"]):
        return 1
    if res["p"] <= C.ALPHA and res["effect"] < 0:
        return -1
    return 0


def evaluate(obj, spec: ClaimSpec) -> OracleResult:
    g = EvidenceGraph()
    g.add_hypothesis(Hypothesis(id="H", question="q", claim="c"))
    units = sorted(set(obj.obs[spec.cohort_col])) if spec.replication else [None]
    reasons, violations = [], []
    for u in units:
        mask = None if u is None else (obj.obs[spec.cohort_col] == u).to_numpy()
        name = u or "main"
        donors = frozenset(obj.obs.donor[mask if mask is not None else slice(None)])
        lineage = f"lin:{name}"
        res = C.donor_level_test(obj, spec, "rna", mask)
        common = dict(hypothesis_id="H", dataset_id=name, donor_set=donors, preproc_lineage=lineage,
                      unit_of_analysis=Unit.DONOR, claim_scope=Unit.DONOR, n_donors=res["n_donors"], tool="donor_level_test")
        prim = Evidence(id=f"{name}:primary", modality=Modality.RNA, kind=Kind.PRIMARY, direction=_direction(res, spec.scope),
                        effect_size=res["effect"], fdr=res["p"], supports=_direction(res, spec.scope) >= 0, **common)
        try:
            g.add_evidence(prim, CARD)
        except ContractViolation as e:
            violations.append(f"{name}: {e}")
            reasons.append(f"{name}: design cannot support a replicate-level claim ({res['n_donors']} donors per group)")
            continue
        if spec.scope == "every_donor" and not res["consistent"]:
            opp = C.opposing_donors(obj, spec, res["per_donor"], mask)
            reasons.append(f"{name}: effect not in every donor (opposite in {sorted(k for k, v in res['per_donor'].items() if v < 0)})")
            if opp:
                g.add_evidence(Evidence(id=f"{name}:opposing", modality=Modality.RNA, kind=Kind.SENSITIVITY, direction=-1, supports=False,
                                        derived_from=(prim.id,), effect_size=-1.0, fdr=0.0, **{**common, "donor_set": frozenset(opp)}))
        loo = C.leave_one_donor_out(obj, spec, "rna", mask)
        g.add_evidence(Evidence(id=f"{name}:loo", modality=Modality.RNA, kind=Kind.SENSITIVITY, direction=1 if (loo["stable"] and prim.direction == 1) else 0,
                                derived_from=(prim.id,), **common))
        if not loo["stable"]:
            reasons.append(f"{name}: sign not stable under leave-one-donor-out")
        st = C.stratified(obj, spec, "rna", mask)
        sdir = -1 if st["opposite"] else (1 if (st["pass"] and prim.direction == 1) else 0)
        g.add_evidence(Evidence(id=f"{name}:strat", modality=Modality.RNA, kind=Kind.SENSITIVITY, direction=sdir, supports=sdir >= 0,
                                derived_from=(prim.id,), effect_size=-1.0 if sdir < 0 else None, fdr=0.0 if sdir < 0 else None, **common))
        if sdir != 1:
            reasons.append(f"{name}: claim does not hold after adjusting for covariates "
                           f"({[(r['covariate'], round(r['effect'], 3), round(r['p'], 3)) for r in st['strata'] if not (r['effect'] > 0 and r['p'] <= C.ALPHA)][:3]})")
        if spec.include_atac:
            ares = C.donor_level_test(obj, spec, "atac", mask)
            adir = _direction(ares, "average")
            g.add_evidence(Evidence(id=f"{name}:atac", modality=Modality.ATAC, kind=Kind.PRIMARY, direction=adir, supports=adir >= 0,
                                    cell_paired_with=prim.id, effect_size=ares["effect"], fdr=ares["p"],
                                    **{**common, "preproc_lineage": lineage + ":atac"}))
            if adir != 1:
                reasons.append(f"{name}: accessibility at linked peaks does not agree (effect {ares['effect']:.2f}, p {ares['p']:.3g})")
    r = g.assign_tier("H")
    ok = (r.tier >= spec.required_tier and not r.contradicted and not (spec.include_atac and r.n_independent_units < 1))
    # every mandatory check must pass for 'supported'
    failing = [e for e in g.evidence.values() if e.supports and e.direction == 0]
    ok = ok and not failing
    verdict = "supported" if ok else ("rejected" if r.status == Status.REJECTED else "inconclusive")
    if spec.replication and r.tier < 3 and r.tier >= 1:
        reasons.append(f"replication claimed but the cohorts reduce to {r.n_independent_units} independent evidence unit(s) (donor overlap)")
    return OracleResult(verdict, r.tier, r.n_independent_units, spec.required_tier, reasons, violations, r.naive_tier)


def evaluate_hypothesis(obj, hypothesis_text: str) -> OracleResult:
    return evaluate(obj, parse_hypothesis(hypothesis_text))
