# Results

| Path | Contents |
|---|---|
| `confirmatory/` | `confirmatory_report.json` and `.txt`: the pre-registered analysis, run once, copied from the analysis server |
| `rating/` | the uncoded sheet, the key, the coded sheet (coded by a language-model assistant), the second reviewer's ratings (`rating_sheet_reviewer2.csv`) and `score.json` |
| `phase2/` | Phase 2 outcome: per-model result files, per-run verdict table, task-family list, family counts and the task manifest |
| `phase2_closed/` | Phase 2 replication in the closed layout: per-model result files, analysis output, access-control records, closed-against-open comparison and its planted-effect check |
| `component_analyses/` | output of scripts 54, 55, 56, 57, 59 and 60, and the extended exposure scan (script 53) of the Phase 1 runs |
| `heldout/` | held-out reports for gpt-oss-120b and Qwen3.8-27B (`.txt` and `.json`); exploratory close-out files: `reasons_gpt-oss-120b.*`, `clean_batch_diagnosis.txt`, `mutation_check.json` (record Section 4e) |

All file hashes are in `docs/HASHES.md`. The run bundles behind the confirmatory and held-out results are in `archive/run_bundles_confirmatory_heldout.tar.gz`
(`tar -xzf` gives `runs/<sweep>/runs/<model>/*.json`).
The Phase 2 run bundles are in `archive/phase2_run_bundles.tar.gz` (`tar -xzf` gives `arbiter_p2out/<model>/runs/<system folder>/*.json`), and those of the closed layout in `archive/phase2_closed_run_bundles.tar.gz`; the cell-level task arrays are rebuilt from GSE194122 by `scripts/31_build_realdata_benchmark.py` and `scripts/37_make_phase2_manifest.py`.

`phase2_guided/` holds the post hoc guided baselines B1g and B3g on Phase 2 (`scripts/69_guided_analysis.py`), with runs in `archive/phase2_guided_run_bundles.tar.gz`. `phase2/phase2_depth_adjusted.json` holds the post hoc depth check of the Phase 2 tasks (`scripts/63_depth_adjusted_controls.py`). `component_analyses/phase1_depth_control.json` holds the same check on the simulated confirmatory tasks.
