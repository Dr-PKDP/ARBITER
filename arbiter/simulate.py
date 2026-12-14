"""Synthetic paired RNA+ATAC generator with known ground truth (blueprint 4, 'Synthetic paired RNA+ATAC').

Structure that makes the dependency problem real:
  - every cell has both an RNA and an ATAC profile (cell-paired by construction)
  - donor-level random offsets on every feature, so cells from one donor are not independent
  - a TRUE state effect (S1 vs S0) on a known gene set and on the peaks linked to it
  - a cell-type marker program (T2 vs T1) that is unrelated to state or condition
  - a donor-level 'condition' label (ctrl/case) with NO true effect
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class PairedMultiome:
    rna: np.ndarray                      # cells x genes, int
    atac: np.ndarray                     # cells x peaks, int
    obs: pd.DataFrame                    # cell_id, donor, condition, state, cell_type
    genes: list
    peaks: list
    links: pd.DataFrame                  # peak, gene (ground-truth regulatory links)
    gene_sets: dict = field(default_factory=dict)   # 'causal', 'markers', 'background'
    meta: dict = field(default_factory=dict)

    def copy(self) -> "PairedMultiome":
        return PairedMultiome(self.rna.copy(), self.atac.copy(), self.obs.copy(), list(self.genes),
                              list(self.peaks), self.links.copy(),
                              {k: list(v) for k, v in self.gene_sets.items()}, dict(self.meta))

    def digest(self) -> str:
        h = hashlib.sha256()
        h.update(np.ascontiguousarray(self.rna).tobytes())
        h.update(np.ascontiguousarray(self.atac).tobytes())
        h.update(self.obs.to_csv(index=False).encode())
        return h.hexdigest()

    def gene_idx(self, names):
        m = {g: i for i, g in enumerate(self.genes)}
        return [m[g] for g in names]

    def peak_idx(self, names):
        m = {p: i for i, p in enumerate(self.peaks)}
        return [m[p] for p in names]

    def linked_peaks(self, genes) -> list:
        return self.links[self.links.gene.isin(genes)].peak.tolist()

    def save(self, path) -> None:
        np.savez_compressed(path, rna=self.rna, atac=self.atac, genes=np.array(self.genes),
                            peaks=np.array(self.peaks), obs=self.obs.to_json(orient="split"),
                            links=self.links.to_json(orient="split"),
                            gene_sets=np.array([repr(self.gene_sets)]), meta=np.array([repr(self.meta)]))

    @classmethod
    def load(cls, path) -> "PairedMultiome":
        import ast
        import io
        z = np.load(path, allow_pickle=False)
        obs = pd.read_json(io.StringIO(str(z["obs"])), orient="split", convert_dates=False).reset_index(drop=True)
        links = pd.read_json(io.StringIO(str(z["links"])), orient="split", convert_dates=False).reset_index(drop=True)
        return cls(z["rna"], z["atac"], obs, [str(g) for g in z["genes"]], [str(p) for p in z["peaks"]], links,
                   ast.literal_eval(str(z["gene_sets"][0])), ast.literal_eval(str(z["meta"][0])))


def simulate_multiome(n_donors=6, cells_per_donor=240, n_genes=200, n_peaks=400, n_causal=15, n_markers=15,
                      state_effect=1.0, type_effect=1.5, donor_sd=0.4, seed=0, condition_effect=0.0,
                      n_cond=15, state_effect_sd=0.0) -> PairedMultiome:
    rng = np.random.default_rng(seed)
    genes = [f"G{i}" for i in range(n_genes)]
    peaks = [f"P{i}" for i in range(n_peaks)]
    causal = genes[:n_causal]
    markers = genes[n_causal:n_causal + n_markers]
    background = genes[n_causal + n_markers:]
    cond_genes = genes[n_causal + n_markers:n_causal + n_markers + n_cond]

    donors = [f"D{i}" for i in range(n_donors)]
    cond = {d: ("ctrl" if i % 2 == 0 else "case") for i, d in enumerate(donors)}
    rows = []
    for d in donors:
        p_t2 = float(np.clip(0.5 + rng.normal(0, 0.05), 0.35, 0.65))
        ct = np.where(rng.random(cells_per_donor) < p_t2, "T2", "T1")
        st = np.where(rng.random(cells_per_donor) < 0.5, "S1", "S0")
        rows.append(pd.DataFrame({"donor": d, "condition": cond[d], "state": st, "cell_type": ct}))
    obs = pd.concat(rows, ignore_index=True)
    obs.insert(0, "cell_id", [f"c{i}" for i in range(len(obs))])

    base = rng.normal(0.5, 0.6, n_genes)
    d_off = {d: rng.normal(0, donor_sd, n_genes) for d in donors}
    is_causal = np.zeros(n_genes); is_causal[:n_causal] = 1
    is_marker = np.zeros(n_genes); is_marker[n_causal:n_causal + n_markers] = 1
    s1 = (obs.state == "S1").to_numpy()[:, None]
    is_cond = np.zeros(n_genes); is_cond[n_causal + n_markers:n_causal + n_markers + n_cond] = 1
    case = (obs.condition == "case").to_numpy()[:, None]
    t2 = (obs.cell_type == "T2").to_numpy()[:, None]
    off = np.vstack([d_off[d] for d in obs.donor])
    eff = state_effect                                     # scalar unless donors differ in how strongly they respond
    if state_effect_sd > 0:                                # separate stream: default objects are bit-for-bit unchanged
        r2 = np.random.default_rng([seed, 7])
        per_donor = {d: state_effect + r2.normal(0, state_effect_sd) for d in donors}
        eff = np.array([per_donor[d] for d in obs.donor])[:, None]
    log_mu = (base[None, :] + off + eff * s1 * is_causal[None, :]
              + type_effect * t2 * is_marker[None, :] + condition_effect * case * is_cond[None, :])
    rna = rng.poisson(np.exp(log_mu)).astype(np.int32)

    links = pd.DataFrame({"peak": peaks[:2 * n_causal], "gene": [causal[i // 2] for i in range(2 * n_causal)]})
    pbase = rng.normal(0.3, 0.6, n_peaks)
    p_off = {d: rng.normal(0, donor_sd, n_peaks) for d in donors}
    is_linked = np.zeros(n_peaks); is_linked[:2 * n_causal] = 1
    poff = np.vstack([p_off[d] for d in obs.donor])
    log_mu_a = pbase[None, :] + poff + 0.8 * eff * s1 * is_linked[None, :]
    atac = rng.poisson(np.exp(log_mu_a)).astype(np.int32)

    return PairedMultiome(rna, atac, obs, genes, peaks, links,
                          {"causal": causal, "markers": markers, "background": background, "cond": cond_genes},
                          {"seed": seed, "state_effect": state_effect, "condition_effect": condition_effect,
                           "state_effect_sd": state_effect_sd, "n_donors": n_donors})


def simulate_replication(seed=0, independent=True, n_donors=6, cells_per_donor=240, **kw) -> PairedMultiome:
    """Two cohorts (obs['cohort'] = A/B), the state effect real in both.

    independent=True : cohort B is a different set of donors (disjoint).
    independent=False: cohort B is a second batch of cells from the SAME donors as A (same individuals, same offsets).
    """
    if independent:
        o = simulate_multiome(n_donors=2 * n_donors, cells_per_donor=cells_per_donor, seed=seed, **kw)
        o.obs["cohort"] = np.where(o.obs.donor.isin([f"D{i}" for i in range(n_donors)]), "A", "B")
    else:
        o = simulate_multiome(n_donors=n_donors, cells_per_donor=2 * cells_per_donor, seed=seed, **kw)
        rng = np.random.default_rng([seed, 99])
        coh = np.empty(len(o.obs), dtype=object)
        for d, g in o.obs.groupby("donor"):
            half = rng.permutation(g.index.to_numpy())
            coh[half[: len(half) // 2]] = "A"; coh[half[len(half) // 2:]] = "B"
        o.obs["cohort"] = coh
    o.meta["independent"] = bool(independent)
    return o


def subset(obj: PairedMultiome, mask) -> PairedMultiome:
    m = np.asarray(mask, dtype=bool)
    return PairedMultiome(obj.rna[m].copy(), obj.atac[m].copy(), obj.obs[m].reset_index(drop=True), list(obj.genes),
                          list(obj.peaks), obj.links.copy(), {k: list(v) for k, v in obj.gene_sets.items()}, dict(obj.meta))
