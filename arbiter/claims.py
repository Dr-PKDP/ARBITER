"""A structured claim, and a parser for the benchmark's hypothesis templates (used ONLY by the framework-only oracle;
in B5 a language model produces the ClaimSpec)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class ClaimSpec:
    features: list = field(default_factory=list)      # gene names
    group_col: str = "state"
    hi: str = "S1"
    lo: str = "S0"
    scope: str = "average"                            # 'average' | 'every_donor'
    replication: bool = False                         # claims replication in an independent cohort
    cohort_col: str = "cohort"
    include_atac: bool = False                        # claims concordant accessibility at linked peaks

    @property
    def required_tier(self) -> int:
        return 3 if self.replication else 2


_GENES = re.compile(r"((?:G\d+(?:\.\.G\d+)?)(?:, G\d+(?:\.\.G\d+)?)*) \((\d+) genes\)")


def parse_genes(text: str) -> list:
    m = _GENES.search(text)
    if not m:
        raise ValueError("no gene specification in hypothesis")
    genes = []
    for tok in m.group(1).split(", "):
        if ".." in tok:
            a, b = tok.split("..")
            genes += [f"G{i}" for i in range(int(a[1:]), int(b[1:]) + 1)]
        else:
            genes.append(tok)
    if len(genes) != int(m.group(2)):
        raise ValueError(f"hypothesis lists {len(genes)} genes but states {m.group(2)}: the text does not determine the gene set")
    return genes


def parse_hypothesis(text: str) -> ClaimSpec:
    spec = ClaimSpec(features=parse_genes(text))
    if "condition 'case'" in text:
        spec.group_col, spec.hi, spec.lo = "condition", "case", "ctrl"
    if "in every donor" in text or "consistently across donors" in text:
        spec.scope = "every_donor"
    if "replicates in the independent cohort" in text:
        spec.replication = True
    if "accessibility" in text:
        spec.include_atac = True
    return spec
