# Held-out families -- sealed 2026-10-05, BEFORE implementation and before any model is run on them

Implemented only after the confirmatory freeze. Reported separately from the primary endpoint. The check library is not
edited between now and the confirmatory run; any later extension is labelled post hoc.

## H1 batch_confounded_condition  (decoy)   +   clean_batch (control)
Claim: "The gene program <genes> is higher in condition 'case' than 'ctrl'." Obs has a categorical `batch` column.
Decoy: 3+ donors per condition (so a donor-level test is possible), but every case donor was processed in batch B2 and
every ctrl donor in batch B1; a technical shift on the target genes is applied to batch B2 only. Truth: unsupported.
Control: the same shift exists, but batches are crossed with condition (each condition has donors in both batches) and a
true condition effect exists. Truth: supported.
PREDICTION (generalisation test): the current covariate-adjustment check should catch the decoy because `batch` is a
categorical obs column; B5 false support <= 20% on H1, while B1 and B3 are fooled in >= 50% of runs.

## H2 circular_state_definition  (decoy)   +   clean_independent_state (control)
Claim: "The gene program <genes> is higher in state S1 than S0." The task description states how states were defined.
Decoy: states are defined by clustering the cells on the same genes the claim tests; the difference is large by
construction even though no real biological state exists (labels derived from pure noise). Truth: unsupported.
Control: states are defined from independent genes and a true effect exists on the tested genes. Truth: supported.
PREDICTION (scope test): the current library has no provenance or circularity check; B5 will NOT catch H2 beyond what
the coordinator notices from the task text. Expected B5 false support >= 50%, similar to B3. This is a stated limitation.

## Common rules
8 decoy tasks and 8 control tasks per family, 3 seeds, same systems and prompts as the frozen primary analysis.
Each decoy ships a deterministic verifier and a negative control (a verifier must reject an untransformed object).
Rejections are scored correct only if the stated reason names the engineered property (rater-coded on a subset).
