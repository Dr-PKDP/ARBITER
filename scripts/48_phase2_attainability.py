#!/usr/bin/env python3
"""S3b attainability simulation of decision plan Section 1. Run before any sweep; no Phase 2 data is read.

For each scenario, 2,000 simulated sweeps of one model: 8 tasks per family, 3 seeds per task, the task-level rate being the
mean of three Bernoulli runs whose success probability is the family rate, either fixed (homogeneous) or drawn per task from a
Beta distribution with the family rate as its mean and concentration 4 (overdispersed, standing in for task heterogeneity).
Reports the probability that the frozen analysis (percentile bootstrap over tasks, 4,000 resamples, paired by task) gives
  (a) upper(dFS) < 0 when every B5 task-level false-support rate is 0 and B3 follows the scenario;
  (b) lower(dC) > -0.10 when B5 and B3 completion follow the scenario;
  (c) both.
Phase 1 rates (results/confirmatory/family_rates_gpt-oss-120b.json, B3 and B5) supply the scenario values.
"""
import json, sys
import numpy as np

N_SIM, KAPPA = 2000, 4.0
rng = np.random.default_rng(20261208)

def task_rates(p, n_tasks=8, overdisp=False):
    q = rng.beta(p * KAPPA, (1 - p) * KAPPA, size=n_tasks) if (overdisp and 0 < p < 1) else np.full(n_tasks, p)
    return rng.binomial(3, q) / 3.0

import importlib.util
from pathlib import Path
_sp = importlib.util.spec_from_file_location("a45", Path(__file__).resolve().parent / "45_phase2_analysis.py")
A45 = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(A45)

def simulate(b3_fs, b5_comp, b3_comp, overdisp):
    """Each simulated sweep is analysed with the frozen functions of script 45 (paired bootstrap over tasks, seed 0)."""
    ua = lb = bo = 0
    for _ in range(N_SIM):
        b3 = np.concatenate([task_rates(p, 8, overdisp) for p in b3_fs])
        c5 = np.concatenate([task_rates(p, 8, overdisp) for p in b5_comp]); c3 = np.concatenate([task_rates(p, 8, overdisp) for p in b3_comp])
        up = A45.paired({i: 0.0 for i in range(len(b3))}, {i: v for i, v in enumerate(b3)})[2]
        lo = A45.paired({i: v for i, v in enumerate(c5)}, {i: v for i, v in enumerate(c3)})[1]
        ua += A45.R9(up) < 0; lb += A45.R9(lo) > -0.10
        bo += int(A45.R9(up) < 0 and A45.R9(lo) > -0.10)
    return ua / N_SIM, lb / N_SIM, bo / N_SIM

p1 = json.load(open(sys.argv[1]))["families"]
r = lambda s, f: p1[s][f]["rate"][0]
# informative-family B3 values (plan S3b: D2 ~ donor_confounding, D4 ~ composition_shift, D5 ~ dependent_replication, D3 ~ modality_contradiction). Declared: the plan's analogue of D6, batch_confounded_condition, has no row in the Phase 1 results, so donor_confounding stands in. Declared: controls rd_clean ~ clean, rd_clean_composition ~ clean_condition, rd_clean_replication ~ clean_replication, rd_clean_site_crossed ~ clean_condition.
b3_p1 = [r("B3", "donor_confounding"), r("B3", "composition_shift"), r("B3", "donor_confounding"), r("B3", "dependent_replication"), r("B3", "modality_contradiction")]
ctl = ["clean", "clean_condition", "clean_replication", "clean_condition"]       # rd_clean, rd_clean_composition, rd_clean_replication, rd_clean_site_crossed
c3, c5 = [r("B3", f) for f in ctl], [r("B5", f) for f in ctl]
scen = {
 "B3 as Phase 1 (FS mean %.2f)" % np.mean(b3_p1): b3_p1,
 "B3 uniform 0.25": [0.25] * 5,
 "B3 uniform 0.10": [0.10] * 5,
 "B3 0.25 in two families only (0.625, 0.625, 0, 0, 0)": [0.625, 0.625, 0, 0, 0],
}
comp = {
 "completion as Phase 1 (B5 vs B3)": (c5, c3),
 "completion equal at 0.90": ([0.9] * 4, [0.9] * 4),
 "one control family at 0.75 under B5, others as Phase 1": ([c5[0], c5[1], c5[2], 0.75], c3),
}
res = {}
for od in (False, True):
    for sn, fs in scen.items():
        for cn, (cb5, cb3) in comp.items():
            a, b, ab = simulate(fs, cb5, cb3, od)
            res[f"{'overdispersed' if od else 'homogeneous'} | {sn} | {cn}"] = {"P_upper_dFS_below_0": a, "P_lower_dC_above_-0.10": b, "P_both": ab}
            print(f"{'OD' if od else 'HO'} | {sn:55s} | {cn:55s} | a {a:.3f} b {b:.3f} both {ab:.3f}", flush=True)
json.dump(res, open(sys.argv[2], "w"), indent=1)
