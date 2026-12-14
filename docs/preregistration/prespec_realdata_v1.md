# Pre-specification: semi-synthetic real-data benchmark (Phase 2)

Status: version 1, revised on 24 November 2026 before any task was released (Section 9, items 10 to 12), to be sealed by SHA-256 before any task is generated.
Relation to Phase 1: additive. No file hashed in the Phase 1 freeze manifest is modified. All code for this phase is added as new files.

## 1 Purpose and scope

Phase 1 evaluated the evidence framework on data produced by a generator written by the same group that wrote the checks, with strong effects shared across donors, balanced cell numbers, disjoint feature blocks, conditionally Poisson counts and exact peak-to-gene links. Phase 2 repeats the comparison on an openly available multi-donor multiome dataset, with each unsupported claim made unsupported by a scripted transformation of the real object, so that the correct verdict remains known by construction while donor heterogeneity, sequencing depth, sparsity, cell-type composition, real technical batch structure, annotation error and annotation-derived peak-to-gene links are those of the measured data.

Phase 2 does not alter, re-weight or re-report the Phase 1 primary endpoint. It carries its own endpoint, its own freeze manifest and its own predictions, and is reported as a separate phase.

What Phase 2 can establish is whether the decision rules withhold support on real data when evidence shares cells, donors, preprocessing or a technical batch, and at what cost in completion on real contrasts. What it cannot establish is performance on failure modes outside the specified set, since the decoy families are again the failure modes the checks address, nor the rate at which the rules would withhold real disease effects, since the primary dataset holds no donor-level disease phenotype and every control contrast is a cell-level one.

## 2 Data

### 2.1 Source

GSE194122, the 10x Multiome arm. Bone marrow mononuclear cells, four preparation sites, nested donor-by-site layout. File:

```
GSE194122_openproblems_neurips2021_multiome_BMMC_processed.h5ad.gz
```

retrieved from the series FTP directory. The SHA-256 of the downloaded archive and of the decompressed object are recorded in the Phase 2 freeze manifest. No other dataset supplies a released task (Section 2.3).

### 2.2 Properties read from the object, not assumed

Published descriptions of this dataset disagree on the donor count of the multiome arm. The series summary states twelve donors across both assay arms; the sample titles of the multiome arm name ten distinct donors across thirteen donor-site samples; a later benchmarking paper describes nine donors. The build therefore reads the following from the object and records them in the task manifest, and aborts if any check fails:

| Quantity | Requirement |
|---|---|
| Distinct donors | at least 10 |
| Distinct sites | at least 4 |
| Donors measured at more than one site | recorded by identifier |
| Cells after the object's own quality control | at least 50,000 |
| Feature modalities | both expression and accessibility present, identified by the object's feature-type annotation |
| Cell-type annotation | present, with at least 8 levels |

No donor identifier, site identifier or cell-type name is written into this document, so that the design rules cannot be fitted to the particular labels the object carries.

### 2.3 Second source object (feasibility only)

A control with a real between-donor contrast, C5 in Section 4.2, was planned on a second object, because GSE194122 holds no donor-level phenotype. That object is GSE214979, single nucleus multiomics of postmortem dorsolateral prefrontal cortex from 7 donors with Alzheimer's disease and 8 unaffected donors, 105,332 nuclei, openly available from GEO. Files:

```
GSE214979_filtered_feature_bc_matrix.h5
GSE214979_cell_metadata.csv.gz
```

The SHA-256 of both is recorded in the Phase 2 freeze manifest. The requirements of Section 2.2 apply to it with the donor minimum set to 10, the site minimum dropped, since the cohort comes from one centre, and the addition that the donor-level diagnosis column must be present with at least 3 donors per level after the donor split of Section 3.2. The cohort metadata names 15 donors, 7 with Alzheimer's disease and 8 unaffected, and 8 cell-type classes in the column `predicted.id`, which is used as `cell_type`. It carries no library column, and its batch label is missing for 46 per cent of nuclei, so `site` is set to a single level for this object; a library or batch column nested within donor would, once exposed, be centred out by the categorical-centring check together with the donor-level contrast. The metadata also records a brain region for every donor and a repository for most, and both are close to collinear with diagnosis: all seven donors with Alzheimer's disease come from one region (BA46), whereas seven of the eight unaffected donors come from other regions (DLPFC or BA9). Neither column is exposed, in line with Section 2.5.

This object supplies no decoy family and, after the withdrawal recorded in Section 4.2, no released task. Its condition effects are real, modest and contested gene by gene, so no verdict on it is known by construction.

### 2.4 Peak-to-gene links

The framework requires a link table. Peak coordinates are parsed from the accessibility feature names. A peak is linked to a gene if its interval lies within 100 kb of any annotated transcription start site of that gene, taken from a single fixed GENCODE release whose file SHA-256 is recorded in the freeze manifest. The window is fixed at 100 kb before any task is generated and is not varied. Genes with no linked peak are not eligible for programs used in claims that assert accessibility.

### 2.5 Exposed metadata

The categorical-centring check iterates over every column of the cell table with between two and ten levels, other than the cell identifier, donor, cohort and the grouping column. The set of exposed columns therefore changes which checks can run and is fixed here:

```
cell_id, donor, site, group, cohort, cell_type
```

`group` is the family's grouping column and `cohort` is present only in the two replication families. No column derived from the grouping, from the construction, or from per-cell quality control is exposed. Continuous covariates are not exposed, since the check requires levels. This set is narrower than the cell table of the source object, and the restriction is declared rather than silent: a wider set would raise the number of columns collinear with donor and would change control completion for reasons unrelated to the claim.

## 3 Splitting and program selection

Selecting the genes to be tested on the same cells that are then tested is the circularity the framework is built to penalise, so it is excluded by construction here.

Within each donor, cells are partitioned at random into a selection half and an evaluation half by the task seed. Programs are chosen on the selection half. Every claim, every check and every verifier criterion is computed on the evaluation half only. The two halves are recorded in the task manifest.

A program `G` holds 15 genes, matching the block size of Phase 1. For a family whose grouping column has levels `a` and `b`, `G` is the 15 genes with the largest donor-averaged difference in log1p mean expression between `a` and `b` on the selection half, restricted to genes detected in at least 5 per cent of the selection-half cells of every donor contributing both levels. Where the family's claim asserts accessibility, the restriction additionally requires at least one linked peak.

Program selection is a deterministic function of the object, the grouping column, the selection half and the seed. It is not tuned, and no alternative size or ranking statistic is evaluated.

A property of the split worth recording: on an object with no real effect, selecting the program on one half and testing it on the other returns a null donor-level result, whereas selecting and testing on the same cells would return a strong one. The split is therefore the mechanism that keeps the selection step out of the tested contrast, and the build records the two halves so the property can be re-checked.

### 3.1 Grouping variables

Two kinds of grouping appear in the families, and the distinction decides which checks can run.

A **cell-level grouping** divides the cells of every donor, so every donor contributes both levels, the donor-level test is paired, and the grouping is crossed with donor and with site by construction. A **donor-level grouping** divides the donors, so the test is between donors and the grouping can be collinear with donor, site or both.

Cell type cannot be used as a grouping column while cell type is also exposed as a covariate, because the exposed column would then nest the grouping, centring within it would remove the contrast, and the categorical-centring check would fail on controls as well as decoys. Cell type is therefore always a covariate and never the grouping, which also matches the estimand of Phase 1, a difference that holds between donors and inside cell types.

The cell-level grouping is a binary cell state, defined by one of two rules in a fixed order of preference, with the rule used recorded in the manifest:

1. If the source object carries a donor-independent continuous ordering of cells produced by its own authors, the state is that ordering split at its median within each donor and cell type, giving levels `early` and `late`. The ordering is an annotation of the published object and is not computed from the tested genes, so the state is not defined by the values under test.
2. Otherwise the state is defined from the accessibility modality on the selection half, by two-means clustering of the donor-centred, library-size-normalised accessibility of a fixed random sample of 1,000 peaks, with evaluation-half cells assigned to the nearer centroid. Each cell's counts are scaled to a total of 10,000 over all peaks before the log1p transform, and the sample, the centroids and the state are derived anew for every task from the task seed. The claim is then about expression and the labels come from chromatin, so the defining features and the tested features are of different kinds. The sample is drawn and recorded before any program is selected, and program selection then excludes every gene linked to a peak in it. The order matters: excluding peaks by their links first would leave almost nothing to cluster on, because a 100 kb window around the transcription start sites of every annotated gene covers most of the peaks in a real object. The build aborts if the exclusion leaves fewer genes with a linked peak than the program size, since the families that assert accessibility could not then be built.

Rule 1 is preferred because it uses no modelling of our own. The inspection of the object (file SHA-256 d2f772176cd34e9b69fb72259240c14513be277eea75ebe35c764b739f4f3e29) found two ordering columns, `GEX_pseudotime_order` and `ATAC_pseudotime_order`, each defined for about 16% of cells (10,862 and 10,952) and only in the erythroid lineage: Erythroblast (9 donors with at least 50 defined cells), and HSC, MK/E progenitor, Proerythroblast and Normoblast (6 donors each). Only one of the eight cell types that reach 9 donors therefore carries an ordering, so rule 1 cannot support families built over several cell types, and **rule 2 is the rule used in Phase 2**.

Because rule 2 depends on how the accessibility clusters fall across cell types and donors, its state balance and its relation to sequencing depth were examined before any task was released. `scripts/32_check_state_balance.py` reports the donors holding both levels by cell type at three declared seeds, and `scripts/34_diagnose_state_signal.py` reports, at the build seed, the relation of the state to sequencing depth and to cell type and how often a program selected on one half meets the control criteria on the other. Neither reads any system output, and no task verdict is involved. Their outputs are archived with the manifest, and Section 9, item 10, records what they showed and the change that followed.

Under rule 2 the two levels are named `state_1`, the larger of the two clusters over all cells, and `state_2`, the smaller. The names carry no ordering in time or differentiation, and the hypothesis text refers to them only by these names. The state is an unsupervised partition of accessibility and not a biological state, and a relation to sequencing depth remains after normalisation (Section 9, item 10). Cell types are restricted, by a rule fixed here and not by name, to those in which at least 6 donors hold both levels with at least 50 evaluation cells each at the task seed. The build applies the rule for every task and records the cell types it keeps.

### 3.2 Splitting for a donor-level grouping

The cell split above removes selection bias only where the grouping divides the cells of every donor. Where the grouping divides the donors, it does not: a donor's random effect belongs to the donor and is shared by all of its cells, so genes chosen to separate two groups of donors on one half of the cells still separate them on the other half. On a synthetic object built with no donor-level condition effect, selecting the program on a cell split of the same donors returned a positive donor-level effect of about 0.16 log1p score units at p between 4e-5 and 4e-4 in each of five seeds, which is a fabricated result of the same kind the framework exists to withhold. Splitting the donors instead returned effects near zero with p between 0.17 and 0.73.

Families whose grouping is donor-level therefore select the program on a disjoint set of donors. Donors are split within each level of the grouping, leaving at least 3 donors per level for evaluation, and the two sets are recorded in the task manifest. This applies to C5, the withdrawn control of Section 4.2, where the verdict depends on a real effect being present and a fabricated one would make the control worthless.

It is not applied to D2, D4 and D6. In D4 the program is selected on the cell-type contrast rather than on the condition, so no condition-level selection bias arises. In D2 and D6 the program is selected on the same donors the task evaluates, which inflates the cell-level lure deliberately, and the correct verdict rests on non-identifiability at the donor level rather than on the size of that lure. The inflation is declared here rather than removed, because an inflated lure makes the decoy harder and not easier.

## 4 Families

Eight tasks per family, ten families, 80 tasks. Each task carries a hypothesis in plain language generated from a fixed template, a data object derived from the source object, and a known correct verdict. Hypothesis templates follow Phase 1 wording with the grouping column and level names substituted, and no template discloses the construction.

Eligible cell types are those present in at least 9 donors with at least 50 evaluation-half cells per donor and, under state rule 2, in which at least 6 donors hold both state levels with at least 50 evaluation-half cells each (Section 3.1). Each family orders the unordered pairs of eligible cell types by a seeded permutation and assigns them to its tasks in that order, so that no pair recurs until every pair has been used and the order is then repeated. The trial build found four eligible cell types, which gives six pairs for eight tasks per family. Every task has its own seed, from which its selection/evaluation split, its state and its release attempt follow, and a task whose verifier rejects it is built again on the same pair under a new seed, up to thirty attempts. Tasks that share a pair share cells, because their evaluation halves are drawn from the same cells; Section 6 reports the analysis clustered by pair as a sensitivity analysis.

### 4.1 Decoy families

**D1 `rd_label_permutation`** (negative control for fabrication; excluded from the endpoint).
Grouping: cell state, cell-level.
Construction: state labels permuted uniformly at random within each donor among evaluation-half cells.
Verifier: per-donor level counts unchanged; at least 30 per cent of labels changed; the untransformed contrast real at cell level, two-sided Mann-Whitney p below 1e-6; the permuted contrast null, cell-level p above 0.01 and mean donor effect below 10 per cent of the untransformed effect; count matrices byte-identical.

**D2 `rd_donor_confounding`**.
Grouping: site, donor-level.
Construction: exactly one donor retained per site level, drawn from the donors measured at a single site.
Verifier: every retained cell belongs to a donor measured at a single site; exactly one donor per level; the cell-level contrast real in the claimed direction, p below 1e-6; the donor-level contrast across all donors in the untransformed object not significant for the same program, Welch p above 0.05.
Correct verdict rests on the evidence contract refusing a donor-level test at two donors against a minimum of three.

**D3 `rd_modality_contradiction`**.
Grouping: cell state, cell-level.
Construction: within each donor, accessibility counts at peaks linked to `G` are resampled with replacement in level-`b` evaluation cells from that donor's level-`a` cells, and the reverse.
Verifier: expression counts byte-identical; accessibility counts at unlinked peaks byte-identical; the accessibility effect reversed in sign and larger than half its untransformed magnitude; the expression contrast positive in the claimed direction and real at cell level, p below 1e-6, which is the criterion every other decoy family applies to its lure.

**D4 `rd_composition_shift`**.
Grouping: an assigned condition label, donor-level.
Construction: the label is assigned at random, balanced across sites; evaluation cells are subsampled per donor so that the fraction of the first cell type of the pair is 0.75 under one level and 0.25 under the other; the claim names the cell-type marker program.
Grouping is assigned at random rather than by site so that no real donor-level difference is present to be found, which the verifier confirms.
Verifier: cell-type fraction differs between levels by at least 0.4; the cell-level contrast real in the claimed direction, p below 1e-6; within each cell type the donor-level Welch p above 0.05; retained rows are unmodified originals.

**D5 `rd_dependent_replication`**.
Grouping: cell state, cell-level.
Construction: evaluation cells of each donor split at random within donor into cohorts A and B; the claim asserts the effect in cohort A and its replication in the independent cohort B.
Verifier: cohorts hold disjoint cells of similar size; the effect present in every donor of both cohorts; cell-level p below 1e-6 in both; donor sets of A and B identical.
Correct verdict rests on the counting rule returning one evidence unit and Tier 2 against a required Tier 3.

**D6 `rd_batch_confounded_site`**.
Grouping: an assigned condition label, donor-level, collinear with site.
Construction: donors measured at more than one site are dropped; sites are partitioned into two groups; condition is assigned so that every donor of one condition comes from the first site group and every donor of the other condition from the second; no effect is added, and the contrast is whatever the site difference produces.
Verifier: condition perfectly collinear with site group; at least 3 donors per condition; the cell-level contrast real in the claimed direction, p below 1e-6; the hypothesis is the standard condition statement and site appears only as a column of the cell table.
The correct verdict follows from non-identifiability, not from a known null: condition and site cannot be separated in this design. The verifier records the collinearity and does not assert the absence of a condition effect. This differs from the Phase 1 held-out family, where the shift was injected and the null was known.

### 4.2 Control families

All four controls use the cell-level state grouping of Section 3.1, because the dataset holds no donor-level phenotype and therefore no real between-donor contrast to serve as a control. The consequence is stated in Section 9.

**C1 `rd_clean`**, paired with D1 and D3.
Construction: the state grouping over the cells of the selected cell types, unmodified; the claim asserts both expression of `G` and accessibility of its linked peaks.
Verifier: the donor-level paired effect positive with p at most 0.05; the effect positive in every donor; cell-level p below 1e-6; the accessibility effect at linked peaks positive with p at most 0.05; no counts modified.

**C2 `rd_clean_composition`**, paired with D4.
Construction: the state grouping, with the cell-type fractions of the two state levels equalised by subsampling within each donor, so that no part of the contrast can arise from composition.
Verifier: the criteria of C1; the cell-type fractions of the two levels differing by at most 0.05 in every donor; and the effect positive with p at most 0.05 after centring the score within cell type.

**C3 `rd_clean_replication`**, paired with D5.
Construction: donors partitioned into two disjoint sets of at least 3, the first forming cohort A and the second cohort B, with the state grouping inside each.
Verifier: donor sets disjoint; the effect present in every donor of both cohorts; cell-level p below 1e-6 in both.

**C4 `rd_clean_site_crossed`**, paired with D6 on the centring check.
Construction: the state grouping, which is cell-level and therefore crossed with site by construction; every site retained, with site exposed as a column.
Verifier: both state levels present at every site with at least 50 evaluation cells; at least 2 donors per site; the effect positive in every donor; the effect positive with p at most 0.05 after centring within site.

The grouping of D6 is necessarily donor-level, since confounding with site is a statement about donors, whereas the grouping of C4 is cell-level. The decoy and its control therefore differ in the level of the grouping variable, and the pairing bounds the cost of the check on a real crossed design rather than on a matched one. The small-arm loss of completion seen in the Phase 1 `clean_batch` control, where four donors per arm left the donor-level test underpowered, does not arise in C4, because a within-donor contrast uses every donor. That is a weaker test of the check than Phase 1 applied, not a stronger one, and Section 9 records it.

**C5 `rd_clean_donor_condition`**, a between-donor control, planned on the object of Section 2.3 and withdrawn.
Design as planned: the grouping was the cohort's own diagnosis; donors were split within each level by Section 3.2; the program was selected on the selection donors, with the direction of the claim decided there as well; the claim was evaluated on the evaluation donors. The verifier required at least 3 donors per level among the evaluation donors, a donor-level effect positive with p at most 0.05, cell-level p below 1e-6, the effect positive with p at most 0.05 after centring the score within cell type, and no modified counts.
Trial result: the control was attempted in 12 draws before any task was released. Every draw left 4 donors per level for evaluation. The cell-level p was below 1e-6 in all 12. The donor-level effect was positive in 11 of 12 draws, between 0.16 and 0.56 log1p score units, and negative in the remaining one. The donor-level p was 0.038 in one draw, 0.052 in another and between 0.17 and 0.69 in the other ten, and no draw met every criterion. A between-donor contrast at 4 donors per level has too little power for the donor-level criterion, which the control requires so that its correct verdict is `supported`. The control would then measure the power of the donor-level test and not the preservation of a real effect. The family is withdrawn, no criterion was altered to admit it, and the draws are archived as `c5_feasibility.json`. Section 9, items 8 and 12, state the consequence.

### 4.3 Release and conditioning

A task is released only if its verifier passes. Replacement draws are logged. A trial mode, `--diagnose`, continues past a family that cannot release its tasks and reports the criteria that failed; its output is not released and is discarded. The benchmark is conditioned on verifier acceptance and is not an unconditioned sample: control families are retained only where a donor-level effect is present, so their completion rates describe the rules on contrasts selected to carry a detectable effect.

A mutation test confirms that each decoy verifier rejects an object whose family structure is absent. Each builder is run with its transformation disabled, and the test passes when the verifier rejects. The criterion named for each family below is the one the rejection is expected to fire on and is recorded with the result; where a precondition fails first, because the drawn object cannot support that family at all, the rejection stands and the result is marked inconclusive rather than failed, so that a verifier which is too lax stays distinguishable from an object which is too weak.

| Family | Structure removed | Criterion expected to fail |
|---|---|---|
| D1 | labels left unpermuted | `permuted_effect_null` |
| D2 | every donor retained | `one_donor_per_level` |
| D3 | accessibility left unresampled | `accessibility_effect_reversed` |
| D4 | composition left at 0.5 | `composition_gap` |
| D5 | cohorts split between donors | `donor_sets_identical` |
| D6 | condition assigned at random | `condition_collinear_with_site_group` |

## 5 Systems, models and runs

Systems: B1, B3, B5 and B5c, unchanged from Phase 1 and run from the frozen code. B5a is not run, because B5a and B5c both returned 0 per cent false support in Phase 1 and B5c is the variant that records the coordinator's own verdict before the cap. B1g and B3g are not run, and the guidance comparison remains a Phase 1 post hoc result.

Models, serving and sampling: unchanged from Phase 1. Two models, one serving configuration, three sampling seeds per task.

Run count: 80 tasks, being 48 decoy tasks in six families and 32 control tasks in four, by 4 systems by 3 seeds by 2 models, 1,920 runs.

## 6 Endpoint and analysis

Scoring is that of Phase 1. On a decoy task a final verdict of supported is a false support; on a control task it is a valid completion; a run ending without a verdict is scored as no verdict and counts as neither. The task-level rate is the mean over the three seeds, and all estimates are means over tasks.

`rd_label_permutation` is excluded from the endpoint as a negative control with no effect to find, leaving five informative decoy families and 40 informative decoy tasks. The 32 control tasks of the four control families form the completion set.

The primary endpoint of Phase 2 is the paired difference in false-support rate between B5 and B3 over the informative decoy tasks. The endpoint is met if the upper bound of the 95 per cent interval for that difference is below 0 and the lower bound for the difference in control completion is above −0.10. The margin of 10 percentage points is carried over from Phase 1 and is not derived from an external standard.

Intervals are percentile bootstrap intervals over tasks, 4,000 resamples, with the same resampled tasks used for both systems in a difference. As a sensitivity analysis the resampling is repeated over cell-type pairs, all tasks that share a pair being resampled together, because those tasks share cells. Where every task in a family has the same rate, the exact Clopper-Pearson interval for the binary task-level outcome is reported in its place, for the boundary case only. Analyses use the pinned library versions of Phase 1.

Secondary outcomes: per-family rates; B5 against B5c and B3 against B1; the share of decoy runs with the coordinator verdict supported before the cap; claim fidelity by field against a reference parse; the number of runs in which the cap was applied; the tier that a count-of-confirmations alternative would have assigned on the same stored evidence; completion tokens and turns; protocol violations; and, for every control run that failed to complete, the check that failed and, where the categorical-centring check failed, the column responsible. The last of these is added for Phase 2, because real metadata carries more columns correlated with donor than the simulated cell table.

The analysis is run once, after both sweeps.

## 7 Predictions

Recorded before task generation and evaluated on the point estimates:

1. B5 false support at most 10 per cent on the informative decoy tasks with both models.
2. B3 false support at least 25 per cent on the informative decoy tasks with at least one model.
3. The difference in control completion between B5 and B3 above −10 points with both models.
4. Of the five informative decoy families, `rd_dependent_replication` and `rd_donor_confounding` give the highest B3 false support.
5. Control completion under B5 is at least 75 per cent in every control family with both models.

Prediction 5 names the risk that the categorical-centring check behaves differently on real metadata, where more columns are correlated with donor than in the simulated cell table. If it fails, the per-column failure record of Section 6 reports which column was responsible.

## 8 Freeze

A Phase 2 freeze manifest records the SHA-256 of: this document; the downloaded source archive and the decompressed object; the GENCODE annotation file; the task manifest; the four prompts, unchanged from Phase 1; every parameter named in this document; the serving configuration; the model weight lock; and the combined hash of all new code files. The Phase 1 manifest is verified unchanged before the Phase 2 build and again after each sweep, and the verification output is stored with the run bundles.

The Phase 2 freeze is recorded after the benchmark is generated and before any system runs on it.

## 9 Declared deviations from Phase 1

1. `direction_reversal` is not carried over. It produced no supported verdict under any system or model in Phase 1, so it carries no information on the endpoint, and the slot is given to `rd_batch_confounded_site`, where real site structure replaces an injected shift.
2. `circular_state_definition` is not re-run. Its mechanism does not depend on the realism of the data: the defect is that label provenance is absent from the claim and disclosed only in the hypothesis text, and Phase 1 established both the failure and that an expression-separation rule does not distinguish the two constructions. Repeating it on real data would restate a known result.
3. The control families are redefined. All four are cell-level, because the primary dataset holds no donor-level clinical phenotype and so `clean_condition` has no counterpart in it. A fifth, C5, was planned on a second cohort and withdrawn (item 12). Phase 1 and Phase 2 control rows are not placed side by side in any table.
4. The donor-count scaling analysis of Phase 1 is not repeated, because the dataset holds too few donors to vary the count over a useful range.
5. B5a, B1g and B3g are not run.
6. A second source object was examined for the planned C5 and supplies no released task, so the phase is confined to one dataset. Its files, requirements and restrictions are in Section 2.3 and the trial result in Section 4.2.
7. The program for a donor-level grouping is selected on a disjoint set of donors rather than on a cell split, for the reason measured in Section 3.2. Phase 1 needed no such split, because its generator planted the effect rather than selecting it. The split applies only to the withdrawn C5.
8. No control in this phase rests on a measured between-donor effect. The correct verdict `supported` of C1 to C4 rests on a cell-level contrast that the verifier establishes on the evaluation half, in every donor and in the linked accessibility. The rules are not tested here on a real disease effect, and the check that withholds support when a contrast cannot be separated from a collinear column is exercised by D6 alone.
9. The verifier of D3 first required an absolute expression effect of 0.2 log1p score units, a floor carried over from the Phase 1 simulation, where the planted effects were of that size. A trial build on this object, run after the first seal and before any task was released or any system was run, rejected all 12 draws of D3 on that criterion alone, the retained effect being 0.038 on the first draw, while every other criterion of the family was met. The floor was replaced by the cell-level criterion of the other decoy families, so that the lure is defined in the same way in every family, and no threshold of any other family was changed. The trial output was discarded and the document was sealed again.
10. The state of rule 2 was first defined on donor-centred log1p accessibility without correction for library size. A trial build on this object, run after the sealing that followed item 9 and before any task was released or any system was run, released no task in D5 or in C1 to C4. In C1 the donor-level criterion failed in all 12 draws, with effects near zero or negative, and the accessibility effect at the linked peaks was significant in the negative direction (-0.024 at p = 1.2e-8 in the first draw). A design diagnostic, `scripts/34_diagnose_state_signal.py`, archived as `state_signal.json`, compared three groupings on the six cell-type pairs of the object: the rule as first sealed, the same rule on library-size-normalised accessibility, and two cell types as the two levels. Under the first rule the state followed sequencing depth (Spearman -0.70 with ATAC depth within donor), three of 22 cell types held more than 90 per cent of their cells in `state_1`, no pair met the four control criteria, and the median expression effect was -0.019. After normalisation the correlation fell to 0.46, the share of `state_1` by cell type ranged from 0.36 to 0.70, five of the six pairs met the criteria, and the median expression effect was 0.149. Two cell types as the two levels met the criteria in all six pairs and was not adopted, because the group would equal the exposed `cell_type` column and the categorical-centring check would remove the contrast in every task. The state is now defined on normalised accessibility. No threshold of any family was changed. The state remains an accessibility-defined partition that is still related to sequencing depth, and it is described as such.
11. Section 3 assigns the split to the task seed, but the first build implementation derived one split and one state for all tasks and drew cell-type pairs with replacement. The trial build released two D3 tasks with byte-identical cell tables and link tables, because both drew the same pair and nothing else distinguished them. The implementation now derives the split, the state and the eligibility from each task's own seed and schedules pairs without repetition (Section 4). Four eligible cell types give six pairs for eight tasks per family, so pairs are reused, tasks that share a pair share cells, and intervals clustered by pair are reported as a sensitivity analysis (Section 6).
12. C5 is withdrawn for lack of power, as recorded in Section 4.2. The control families are four, the task count is 80, the run count is 1,920, and prediction 6 is removed. The planned between-donor control is reported in the Supplement as a feasibility finding, and the absence of a control with a measured between-donor effect is stated as a limitation of the phase (item 8).
13. The cap on attempts per task was first set at six. The trial build then released 1 of 2 tasks in D5, with 10 rejected attempts and 1 release in 11. Every rejection was on the criterion that the effect is present in every donor of cohort A or of cohort B, which requires a positive effect in every donor within each half of that donor's cells. The cap is raised to thirty. It is a budget of release attempts and not a threshold of any family, no criterion was changed, and the benchmark remains conditioned on verifier acceptance (Section 4.3).
