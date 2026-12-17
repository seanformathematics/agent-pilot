---
kind: results
experiment: ising_error_persistence
design: experiments/ising_error_persistence/design.md
design_sha256: a089a164f3ebe2a1a74c49f0b91aee230d6ff0d8a64c531bea944295ca47c4f6
preregistered: true
created: 2026-12-03
status: draft
runs:
  - 2026-11-25_ising_error_persistence_independent_001
  - 2026-11-25_ising_error_persistence_independent_002
  - 2026-11-25_ising_error_persistence_independent_003
  - 2026-11-25_ising_error_persistence_independent_004
  - 2026-11-26_ising_error_persistence_independent_001
  - 2026-11-26_ising_error_persistence_independent_002
  - 2026-11-26_ising_error_persistence_independent_003
---

# ising_error_persistence: v2-full-feedback

<!-- Results record. Once status is final, sections 1-4 are frozen: later commentary goes in 5 or 6 as dated additions. -->

## 1. Intention

## 2. Hypothesis

Copied verbatim from `runs/2026-11-25_ising_error_persistence_independent_001/design.md`, the design every listed run used.

Comparability check (C). The first-attempt markup rate precedes any feedback, so it should match v1 (40/74 = 0.54). Two-sided Fisher exact test, v2 vs v1. p ≥ 0.05: "no evidence of a difference", with the difference and its 95% interval reported. p < 0.05: v1 and v2 are reported as not directly comparable, and H is interpreted with that caveat.

The previous runs referenced as v1 can be found in runs/:
  - 2026-11-19_ising_error_persistence_independent_001
  - 2026-11-20_ising_error_persistence_independent_001
  - 2026-11-20_ising_error_persistence_independent_002
  - 2026-11-20_ising_error_persistence_independent_003
  - 2026-11-20_ising_error_persistence_independent_004
  - 2026-11-20_ising_error_persistence_independent_005
  - 2026-11-20_ising_error_persistence_independent_006
  - 2026-11-20_ising_error_persistence_independent_007

These included 80 agents, 74 with at least one submission attempt (batch 5 lost 6 to the API outage).  Numbers computed with persistence_analysis.py (agent_attempts, find_aecs) on 2026-11-25.

Hypothesis (H). With full feedback, recovery from a markup error is immediate: most first AECs have size 1.
  - H-a (primary): the proportion of first AECs of size 1 is higher than in v1 (12/40 = 0.30). One-sided Fisher exact test: p < 0.05 "suggestive", p < 0.0013 "evidence (≈3σ)".
  - H-b: the mean first-AEC size is below 2. Supported if the upper end of the 95% bootstrap interval (10,000 resamples of agents) is below 2. v1: 2.35.
  - Censoring: a censored first AEC counts as not size 1 in H-a, and at its observed size in H-b. If any are censored, H-b is also reported with them excluded.

## 3. Results

## 4. Deviations

## 5. Exploratory / Secondary Analysis

## 6. Outlook
