import pytest
from arbiter.schemas import Evidence, Hypothesis, Modality, Unit, Role, Kind


def ev(id, hid="H1", dataset="DS_A", donors=("d1", "d2", "d3", "d4", "d5"), lineage="L_A",
       modality=Modality.RNA, role=Role.DISCOVERY, kind=Kind.PRIMARY, paired=None, derived=(),
       unit=Unit.DONOR, scope=Unit.DONOR, n_donors=5, direction=1, fdr=0.01, supports=True,
       interp="association", tissue=True):
    return Evidence(id=id, hypothesis_id=hid, dataset_id=dataset, donor_set=frozenset(donors),
                    preproc_lineage=lineage, modality=modality, role=role, kind=kind,
                    cell_paired_with=paired, derived_from=tuple(derived), unit_of_analysis=unit,
                    claim_scope=scope, n_donors=n_donors, direction=direction, fdr=fdr,
                    supports=supports, interpretation=interp, tissue_matched=tissue)


@pytest.fixture
def make_graph():
    from arbiter.evidence_graph import EvidenceGraph
    def _mk(n=1):
        g = EvidenceGraph()
        for i in range(1, n + 1):
            g.add_hypothesis(Hypothesis(id=f"H{i}", question="q", claim="c"))
        return g
    return _mk
