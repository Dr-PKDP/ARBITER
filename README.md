# ARBITER

A benchmark and an evidence-accounting framework for language-model agents that analyse multi-donor, paired RNA and ATAC data.
Tasks have a verdict that is known by construction. The framework counts results that share cells, donors or preprocessing as one
evidence unit, assigns an evidence tier by rule, and caps the agent's verdict at what the tier supports.

Two benchmarks are included. Phase 1 uses simulated multi-donor data with a verdict known by construction (confirmatory sweep, held-out failure modes, post hoc analyses). Phase 2 uses tasks built from the paired RNA and ATAC dataset GSE194122 with planted donor, batch and composition structure. Systems B1, B3, B5, B5a and B5c were run with gpt-oss-120b and Qwen3.8-27B. In Phase 1 the evidence-accounting system B5 lowered false support against the coordinated baseline B3 by 58.7 percentage points [95% interval -71.3, -45.3] with gpt-oss-120b and by 36.7 points [-49.3, -24.7] with Qwen3.8-27B. The Phase 2 results are in `results/phase2/` and, for the replication with agent code confined by the kernel, `results/phase2_closed/`, and, for the post hoc guided baselines, `results/phase2_guided/`; the Phase 1 results are in `results/confirmatory/`, `results/heldout/` and `results/posthoc/`. Every recorded hash is in `docs/HASHES.md`.

## Layout

| Path | Contents |
|---|---|
| `arbiter/` | schemas, unit-of-analysis contracts, evidence graph and tier engine, path broker, simulator, decoy generator, checks, oracle, claims, agent loop, systems B1 B3 B5 B5a B5c, analysis, freeze tool, confirmatory analysis, rating sheet, held-out families (`heldout.py`) |
| `scripts/` | numbered entry points 00 to 70 (see below) and `env.sh` |
| `configs/serving.json` | model serving flags (reasoning parsers per model) |
| `tests/` | 245 tests; invariants were mutation-checked, the held-out tests too (20 of 20 mutations killed, `scripts/17_mutation_check_heldout.py`) |
| `docs/` | hashes, preregistration and sealed specifications, freeze manifests, literature search record (`literature_search_queries.csv`) |
| `results/` | analysis output of both phases, rating sheet and score; see `results/README.md` |
| `archive/` | run bundles (prompts, replies, executed code, outputs and verdicts) of the confirmatory and held-out sweeps and of Phase 2 in the open and closed layouts |

## Scripts

| Script | Purpose |
|---|---|
| `00_build_benchmark.py` | build a development benchmark |
| `01_check_server.sh`, `02_setup_env.sh`, `03_vllm_smoke.sh` | read-only server check, isolated environments, smoke test |
| `04_download_models.py` | download and lock model weights (`--dry-run` first) |
| `05_run_b1.py` | run one system on a benchmark; resumable |
| `06_serve_model.sh` | serve a model with vLLM (key passed through the environment) |
| `07_analyze_runs.py`, `09_compare_systems.py` | per-system analysis and paired comparison |
| `08_run_dev_all.sh` | run every system in sequence; resumable; refuses paths outside the project |
| `10_freeze_manifest.py` | write or verify a freeze manifest |
| `11_cleanup_idle_sessions.sh` | end idle `arbiter_*` tmux sessions only |
| `12_build_confirmatory.py` | build the confirmatory benchmark once |
| `13_confirmatory_report.py` | the pre-registered analysis; refuses incomplete data |
| `14_rating.py` | blinded sheet for the reason check, and scoring |
| `15_build_heldout.py` | build the held-out benchmark once; checks the sealed-definitions hash and seed disjointness |
| `16_heldout_report.py` | held-out report per model, with the sealed predictions applied to the point estimates |
| `17_mutation_check_heldout.py` | mutation check of the held-out tests |
| `18_heldout_reasons.py` | rule-based coding of the reasons on held-out H1 runs (exploratory) |
| `19_clean_batch_diagnosis.py` | runs the check library on the held-out batch tasks (exploratory) |
| `20_donor_scaling.py` | pass rate of the donor-level rule on clean-batch controls at 4 to 12 donors per arm (exploratory) |
| `21_circularity_extension.py` | evaluation of a data-only label-circularity check (`arbiter/provenance.py`; not adopted) |
| `22_family_rates.py` | per-family supported-verdict rates with task-level intervals (manuscript Figure 2, Supplement Table S1) |
| `29_counting_ablation.py` | framework checks with the counting rule disabled, on the reference claims (post hoc, no language model) |
| `23_build_composition_within.py` to `28_verdict_mix_and_tiers.py` | post hoc analyses: guided baselines B1g and B3g, within-cell-type composition shift, analysts without a language model, verdict mix and tiers |
| `30_inspect_realdata_object.py` to `35_freeze_phase2.py` | Phase 2 benchmark: inspection of the GSE194122 object, build, state-balance check, specification seal, freeze |
| `36_run_phase2.sh`, `37_make_phase2_manifest.py`, `40_freeze_phase2_v2.py`, `41_phase2_smoke_seal.py` | Phase 2 run wrapper, run manifest, second freeze, smoke-test seal |
| `38_phase2_g1_checks.py`, `39_phase2_stub_checks.py`, `42_phase2_exposure_scan.py`, `52_phase2_contradiction_sensitivity.py`, `53_phase2_exposure_scan_extended.py`, `43_phase2_presentation_audit.py`, `44_phase2_oracle_accessibility_report.py` | Phase 2 benchmark checks, exposure scan, presentation audit, oracle report |
| `45_phase2_analysis.py`, `46_phase2_monitor.py`, `47_phase2_references.py`, `48_phase2_attainability.py`, `49_make_pairs.py`, `50_make_exposure_lists.py`, `51_phase2_recompute_framework.py` | Phase 2 analysis, run monitor, reference solutions, attainability, pairing, exposure lists, recomputation of stored framework verdicts |
| `54_component_ablation.py`, `60_phase2_ablation_from_record.py` | framework assembled and reduced one component at a time, on reference claims and as a cap on stored coordinator verdicts |
| `55_framework_sensitivity.py` | framework verdicts with added metadata columns, altered depth, sparsity, cell numbers and links, 3 to 12 donors, and chains of overlapping cohorts |
| `56_independent_adjudication.py` | reference verdicts from a joint donor-level model that imports no framework code |
| `57_phase2_donor_disjoint_program.py`, `59_phase2_build_selection.py`, `64_replication_transfer_all_draws.py` | Phase 2: gene program selected on one cohort's donors only; draws accepted and rejected by the verifiers |
| `61_prepare_closed_benchmark.py`, `62_access_control_test.py` | closed-runner layout (task files with empty `gene_sets` and `meta` under neutral names, manifest and key in a separate folder) and its access-control test; `run_b1.py --closed --bench KEY --tasks-dir TASKS` confines agent code with Landlock |
| `65_prepare_closed_layout.sh`, `65_run_phase2_closed.sh` | closed layout of the second phase (code copy, task folder, manifest folder) and the sweeps of B1, B3, B5 and B5c run in it; the results are in `results/phase2_closed/` |
| `66_closed_vs_open.py` | paired comparison of the closed runs with the open runs for every model and system, and a planted-effect check of that comparison |
| `63_depth_adjusted_controls.py`, `64_replication_transfer_all_draws.py` | Phase 2: depth association and two depth adjustments of the released tasks; transfer of a program selected in one cohort over every candidate draw of the replication family |
| `67_audit_reanalyses.py` | reanalyses of stored runs with no model call: family-name exposure, family contributions, control-family completion, rationale counts, power, stored-verdict cap |
| `68_run_guided_closed.py`, `68_run_phase2_guided.sh`, `69_guided_analysis.py` | post hoc guided baselines B1g and B3g on Phase 2 in the closed layout, and their comparison with the closed runs of B1, B3 and B5 (`docs/preregistration/phase2_guided_addendum.md`) |
| `70_make_figures.py` | manuscript Figures 1 to 3 as PDF and SVG, with Figures 2 and 3 read from `results/` (needs matplotlib) |

## Install and test

```
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-pinned.txt && pip install -r requirements-bio.txt && pip install -e .
python -m pytest -q          # expect 245 passed (the confinement test is skipped on kernels without Landlock) (about 2 minutes on a shared host)
```

`requirements-pinned.txt` fixes the three libraries (with Python 3.11.16) that determine the benchmark manifest hashes; other versions generate a different benchmark and a different hash. Run the tests from inside the repository folder. Run from a parent folder, an installed older copy of `arbiter` can be imported instead.
Serving models needs a separate environment with vLLM 0.30.0, PyTorch 2.13.0 (CUDA 13.0 build) and Python 3.11.16. Serving flags are in `configs/serving.json`:
one GPU, `--gpu-memory-utilization` 0.8 (0.5 for gpt-oss-20b), `--max-model-len 32768`, `--max-num-seqs 64`; reasoning parsers `qwen3` for Qwen3.8-27B, `glm45` for GLM-4.7-Flash, none for gpt-oss.
Sampling: temperature 0.6, top-p 0.95 (top-k 20 for Qwen3.8-27B), 8,192 output tokens, 12 turns per agent, 120 s per code execution, 16 workers.
Model revisions: gpt-oss-120b `b5c939de8f`, Qwen3.8-27B `1d4bf0f2ff`, GLM-4.7-Flash `7dd20894a6`, gpt-oss-20b `6cee5e81ee`.

## Reproduce the confirmatory benchmark

```
python scripts/12_build_confirmatory.py OUT_DIR 20261006
```

The manifest SHA-256 must be `04e49c74ae0090749f1181d95c02d55cb4ac00105ecc12c7e6e2cffa79b900a8`. An independent rebuild with NumPy 2.4.4 and
pandas 3.0.2 gave the same hash as the build with NumPy 2.4.6 and pandas 2.3.3.

## Reproduce the held-out benchmark

```
python scripts/15_build_heldout.py OUT_DIR 20262006
```

The builder needs `heldout_families_SEALED.md` at the path in `arbiter/heldout.py` and refuses it if its SHA-256 is not
`77bb3d1c71ad8cd63842d55f6628d23df1c1e42eebf710e887aac9cc2aab071b`. The manifest SHA-256 is
`c2ac35b3c0f76283cc085bf307b775a5cafbc84c29bfc513e30a9f7ea6c7dfd2` with NumPy 2.4.6, SciPy 1.17.1 and pandas 2.3.3. Other versions give a different
hash (checked with NumPy 2.5.3, SciPy 1.18.1, pandas 3.0.5), so pin these three to reproduce it.

## Phase 2 in the closed layout

The sweep scripts read the server root from `ARBI_BASE` (default `/srv/arbiter_root`). Each model is served first with `scripts/06_serve_model.sh`.

```
export ARBI_BASE=/path/to/root
bash scripts/65_prepare_closed_layout.sh FOLDER          # once; FOLDER holds landlock.py, executor.py, run_b1.py, 62_access_control_test.py, 65_run_phase2_closed.sh
bash "$ARBI_BASE/arbiter_closedrun/scripts/65_run_phase2_closed.sh" MODEL PORT
bash "$ARBI_BASE/arbiter_closedrun/scripts/68_run_phase2_guided.sh" MODEL PORT
```

Before the guided sweep, copy `68_run_guided_closed.py` and `68_run_phase2_guided.sh` into `arbiter_closedrun/scripts/` and `posthoc.py` into `arbiter_closedrun/arbiter/`. `scripts/45_phase2_analysis.py`, `66_closed_vs_open.py` and `69_guided_analysis.py` analyse the run folders; each prints its arguments with `--help`, and `67_audit_reanalyses.py` lists them in its header.

## Integrity of frozen files

Files under `arbiter/` and `scripts/` are hashed in the freeze manifests under `docs/freeze/`. For publication, the path prefix of the analysis server in those files and in the run archives was replaced by `/srv/arbiter_root`; no other change was made, and the manifests and the sealed documents in `docs/preregistration/` are unchanged. The freeze verification therefore reports the path-normalised files as changed. Set `ARBI_ROOT` and the paths passed on the command line to local locations.

## License

MIT, see `LICENSE`.
