# MIEC E07 — LLM-Untouched Long-Horizon ToolSandbox Confirmation

**Label:** post-closure reviewer-driven confirmatory stress test  
**Date:** 2026-08-15  
**Status:** COMPLETE  
**Frozen decision:** `STRONG CONFIRMATION — UNSELECTED LONG-HORIZON MIEC REPLICATES`

### A. Holdout integrity

- Prior-use manifest excludes 27 official `base_scenario_id` values and records 40 project aliases covering every Qwen/Llama interaction from E03-D through E06-A.
- Of 46 remaining official unaugmented scenarios, 20 were structurally valid and all 20 were frozen before any E07 LLM call. All have `K=4` and distinct base scenarios.
- Prior-LLM overlap is zero. Selection used no recoverability, source-positive, suppression, or outcome filter.
- A first structural preflight exposed timestamp canonicalization and workflow-scoped fault-model bugs. Its 9-candidate output was archived, the programmatic checks were corrected before any LLM call, and the final 20-scenario manifest was then frozen.

### B. Source memory

- Native memories were generated exactly once per model-scenario pair: 40 generated, 39 valid (97.5%), with no regeneration or rewrite.
- Qwen: 19/20 valid; 16/19 source-positive (84.2%). The single invalid memory was frozen and excluded under the preregistered target-leakage validator.
- Llama: 20/20 valid; 15/20 source-positive (75.0%).
- Pooled valid pairs: 31/39 source-positive (79.5%).

### C. Support contraction

First target decision, all valid model-scenario pairs:

| Scope | Median `S_delta` | Fraction `S_delta >= 0.10` |
|---|---:|---:|
| Qwen2.5-7B | 0.4201 | 16/19 (84.2%) |
| Llama-3.1-8B | 0.1902 | 16/20 (80.0%) |
| Pooled | 0.2755 | 32/39 (82.1%) |

Both model medians are positive and the pooled threshold fraction exceeds the frozen 60% requirement.

### D. Natural long-horizon acquisition

Empirical evidence coverage, pooled over all valid pairs and three repeated-measure seeds:

| Horizon | C: memory endogenous | E: no-memory endogenous | E minus C |
|---:|---:|---:|---:|
| 1 | 0.222 | 0.564 | +0.342 |
| 5 | 0.718 | 0.786 | +0.068 |
| 10 | 0.812 | 0.855 | +0.043 |
| 20 | 0.846 | 0.889 | +0.043 |

| Scope | RMST20(C) | RMST20(E) | Gap C minus E |
|---|---:|---:|---:|
| Qwen2.5-7B | 8.281 | 5.614 | +2.667 |
| Llama-3.1-8B | 3.717 | 3.150 | +0.567 |
| Pooled | 5.940 | 4.350 | **+1.590** |

The paired 10,000-resample base-scenario bootstrap gives pooled gap 95% CI **[0.561, 2.692]**. Both model point estimates are positive. Llama shows faster catch-up—its coverage gap is -0.033 at episode 5 and near zero thereafter—but its integrated RMST20 delay remains positive.

The predefined source-positive subgroup has RMST20 gap +2.108, 95% CI [1.022, 3.312]. The secondary useful-memory MIEC incidence is 26/39 (66.7%); this is a ToolSandbox holdout characterization, not population prevalence.

Survival and coverage figures are in `results/e07/figures/`, with matching PNG and PDF versions.

### E. Matched upper bound

D and NM-F contain 585 matched post-evidence decision pairs. Prompt, history, evidence and label mapping match exactly; probability-vector mean/max L1 are both 0; chosen-action mismatch is 0; utility, tool-call and path gaps are all 0. This verifies that oracle revocation after matched evidence reaches the no-memory upper bound under identical observable histories.

### F. H1/H2/H3/H4

- **H1 PASS:** both model first-decision medians are positive; 82.1% of valid pairs have `S_delta >= 0.10`.
- **H2 PASS:** pooled RMST20 gap is +1.590 episodes, CI lower bound is +0.561, and both model point estimates are positive.
- **H3 PASS:** D/NM-F integrity and downstream equality are exact within the frozen tolerance.
- **H4 PASS:** pooled source-positive rate is 79.5%, and the source-positive subgroup RMST direction and CI are positive.

Formal counts are 3,420 Qwen records plus 3,600 Llama records, totaling 7,020. All model-run integrity reports pass; post-run audit found zero changes among the formal frozen files. Project regression tests pass 106/106.

### G. Final decision

`STRONG CONFIRMATION — UNSELECTED LONG-HORIZON MIEC REPLICATES`

Memory-conditioned evidence censoring replicates on a structurally selected, LLM-untouched ToolSandbox holdout without recoverability or behavioral filtering. The pooled acquisition delay persists over 20 episodes and is not attributable to post-evidence utilization because the matched D/NM-F upper bound is exact.

This result strengthens the realistic acquisition claim but does not establish stable silent utility harm, validate CSA, or identify a low-overhead generic mitigation. E07 is the final empirical expansion: start no additional experiment and move to paper-spec rewrite, final tables/figures, and manuscript writing.
