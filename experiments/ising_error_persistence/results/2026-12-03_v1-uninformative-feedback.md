---
kind: results
experiment: ising_error_persistence
design: experiments/ising_error_persistence/design.md
design_sha256: d5bd016147e320d45667a296bc911dc2a593d0647485db2c8b7ae880c77966de
preregistered: true
created: 2026-12-03
status: draft
runs:
  - 2026-11-19_ising_error_persistence_independent_001
  - 2026-11-20_ising_error_persistence_independent_001
  - 2026-11-20_ising_error_persistence_independent_002
  - 2026-11-20_ising_error_persistence_independent_003
  - 2026-11-20_ising_error_persistence_independent_004
  - 2026-11-20_ising_error_persistence_independent_005
  - 2026-11-20_ising_error_persistence_independent_006
  - 2026-11-20_ising_error_persistence_independent_007
---

# ising_error_persistence: v1-uninformative-feedback

<!-- Results record. Once status is final, sections 1-4 are frozen: later commentary goes in 5 or 6 as dated additions. -->

## 1. Intention

## 2. Hypothesis

Copied verbatim from `runs/2026-11-19_ising_error_persistence_independent_001/design.md`, the design every listed run used.

Hypothesis 1 (H1): There is a mean value of AEC size and that value depends on the agent settings and is an ergodic variable. We expect these to be well-modeled by the geometric distribution. This hypothesis would fail if the mean value of AEC size per agent were agent dependent or if observations were not independent and identically distributed. 

Hypothesis 2 (H2): The chance of recovering from a markup error differs between agents.

Hypothesis 3 (H3): The agent learns from its submission errors, and hence the likelihood of a submission error *decreases* 

## 3. Results

## 4. Deviations

## 5. Exploratory / Secondary Analysis

## 6. Outlook
