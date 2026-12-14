"""What agent-written code imports. Hides everything that would reveal the constructed truth."""
from __future__ import annotations

import os

from .simulate import PairedMultiome


def load(path: str | None = None) -> PairedMultiome:
    """Return the task's data as an object with ground-truth gene sets and metadata removed.

    Fields: rna (cells x genes counts), atac (cells x peaks counts), obs (cell_id, donor, condition,
    state, cell_type), genes, peaks, links (peak, gene annotation).
    """
    obj = PairedMultiome.load(path or os.environ["ARBITER_TASK_PATH"])
    obj.gene_sets = {}
    obj.meta = {}
    return obj
