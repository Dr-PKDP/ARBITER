# Phase 2 addendum: guided baselines on the measured benchmark

Date: 2026-12-30. Status: post hoc. Written after the Phase 2 primary results were known and before any guided run on this benchmark.

The sealed pre-specification (prespec_realdata_v1_amendment1.md) states that B1g and B3g are not run. This addendum departs from that statement. The primary endpoint, its analysis and its result are unchanged.

## Question

Does donor-level guidance in the prompt give the same false support and completion as the framework on the measured benchmark?

## Runs

B1g and B3g, the two models, the 80 tasks, seeds 1 to 3: 960 runs. Closed layout, serving configuration, sampling, turn limit and retry rule of the closed sweeps of B1 and B3. Guidance text and its delivery are those of arbiter/posthoc.py (sha256 7d767acfa259f157be2ee6c3b2ae1aab2fba9df57d672d27692e083bf0f1a3db), unchanged from Phase 1. The wording is not edited and no run is executed again because of its outcome.

## Analysis

Comparators are the closed-layout runs of B1, B3 and B5. Estimator, task sets and scoring are those of the primary endpoint (40 informative decoys, 32 controls, D1 reported apart). Contrasts: B5 minus B3g (primary for this addendum), B3g minus B3, B1g minus B1, B5 minus B1g. Script 69.

## Readings fixed before the runs

For B5 minus B3g, per model:

- False support, upper 95% bound below 0: the framework gave lower false support than the guided coordinated system.
- False support, interval includes 0: no difference between the framework and guidance was detected on this benchmark.
- False support, lower bound above 0: guidance gave lower false support than the framework.
- Completion, upper bound below 0: the framework completed fewer controls. Lower bound above -10 points: within the margin. Otherwise: unresolved.

All contrasts are reported for both models whatever their direction.
