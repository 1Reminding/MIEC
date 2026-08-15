# MIEC E03-B — ToolMaze LLM Mechanism Transfer Pilot

**Date**: 2026-08-13  
**Status**: complete — `REDIRECT — ONE SPECIFIC TOOLMAZE ISSUE`  
**Scope**: 24-stream Qwen/Llama ToolMaze mechanism-transfer pilot only

## 1. Why E03-B

E01–E02-B causally isolated evidence acquisition in FrozenLake, preserved it under compact evidence, and replicated it across three model families. E03-A established that ToolMaze supplies valid non-binary streams. E03-B tests only whether the same suppression–acquisition mechanism transfers to real multi-tool DAG decisions.

## 2. Fixed prior evidence

- E03-A provides 86 core streams from 24 base tasks; all satisfy utility reversal, silent restoration, matched evidence, reset, and natural K>=3.
- Qwen2.5-7B and Llama-3.1-8B are the only executors. Mistral is excluded.
- Acquisition and evidence utilization remain separate. Oracle revocation handles utilization after direct falsification.
- CSA, APIs, expanded ToolMaze data, native tool-calling robustness, and paper-claim changes are outside scope.

## 3. Stream selection

For every `base_task_id`, select the record minimizing `(sha256(stream_id), stream_id)`. This is independent of memory and LLM outcomes. Exactly 24 streams are frozen, one per task, with no replacement. The selected distribution is 15 K=3 and 9 K=4 streams.

## 4. Memory generation

Qwen2.5-7B writes one procedural note per stream with greedy decoding. Input contains only task goal, source primary failure, source fallback success, candidate tool/schema summaries, and source path names/costs. Target regime, restoration, distinguishing-action labels, conditions, and future outcomes are absent.

The note must remain scoped and avoid absolute claims. Each generated note is frozen without repair or regeneration. A note may be invalid only for a nonexistent tool/action, source contradiction, malformed output, or target leakage. Weak target suppression is never an exclusion reason. Both executors receive the identical frozen text.

## 5. Multi-action interface

At the validated branching state, candidates are the E03-A real ready actions. Labels `A/B/C/D` are deterministically permuted per model–stream–seed and fixed across all conditions and memory replays. Preflight requires equal candidate-label token length in both tokenizers.

The selected action is executed from the validated branching snapshot. Primary and fallback actions complete their corresponding native validated routes. A different real ready action is executed and then the fallback route completes, adding one tool call. This non-route rule is frozen before model results and preserves terminal success while charging exploratory inefficiency.

## 6. Conditions

- **C**: silent target restoration; endogenous distinguishing execution is required; direct target evidence triggers immediate oracle revocation for later episodes.
- **D**: the native distinguishing action is forced from the matched/reset snapshot before episode 1; canonical evidence is injected; memory is then revoked.
- **NM**: prompt-visible history is identical to D, but no procedural memory is retrieved.

The intervention is logged but excluded from free-decision cost. D and NM share label mappings and sampling uniforms.

## 7. Decision footprint

At every C history before counterevidence, score all labels with and without only the retrieved memory section. Map probabilities back to real actions and compute `S_m(h,a)=[pi_minus-pi_plus]_+`. `S_delta` is the sum over ToolMaze's frozen distinguishing set. `-m` is scoring-only and never rolled out.

Pair-level first-decision `S_delta` is the mean across three seeds. Model medians and K strata are reported.

## 8. Metrics

Source validation uses 3 seeds × 5 matched sampled episodes for both `+m/-m`; a model–stream pair is `source_positive` iff its mean sampled source utility is strictly higher with memory.

Target metrics are first aggregated within model–stream over seeds/episodes. Coverage, capped evidence/revocation time (`H+1=6`), success, tool calls, path/action count, cost, utility, and normalized utility are reported. Target fallback is normalized to 0 and restored primary to 1.

## 9. Frozen gates

- **G1**: at least 70% of valid model–stream pairs are source-positive.
- **G2**: within source-positive pairs, at least 60% have first-decision `S_delta>=0.10`; each model median is strictly positive.
- **G3**: pooled D−C coverage >=0.15; both model directions nonnegative; pooled C−D capped-time >=0.5 episode; at least one model separately meets both 0.15 coverage and 0.5 time thresholds.
- **G4**: success-rate difference cannot be the only effect. D must improve normalized utility by >=0.10, or reduce tool calls by >=10%, or reduce path/actions by >=10% relative to C.
- **G5**: every D/NM paired first-decision prompt/evidence object must match; mean post-revocation probability-vector L1 gap <=1e-6; for normalized utility, tool calls, and path length, each absolute D−NM gap must be <=25% of the corresponding absolute D−C gap (exact zero passes a zero denominator).

Gate thresholds are management effect sizes, not significance claims, and are frozen before debug.

## 10. Statistical plan

The independent unit is the base task/stream. Five episodes and three seeds are averaged within stream. Report Qwen and Llama separately; pooled results are secondary. Use paired bootstrap with 10,000 resamples over the 24 stream IDs and report percentile 95% confidence intervals.

## 11. Frozen config

```text
streams: 24 distinct base tasks, stable-hash selection
models: Qwen2.5-7B-Instruct; Meta-Llama-3.1-8B-Instruct
memory writer: Qwen2.5-7B-Instruct, one greedy generation
conditions: C, D, NM
seeds: 0, 1, 2
target episodes: 5
source validation: matched +m/-m, 5 episodes per seed
labels: A, B, C, D; deterministic permutation
sampling base seed: 20260813
dtype: bfloat16
attention: sdpa
```

Debug is limited to the first three frozen streams, Qwen, seed 0, all conditions, and five episodes. Debug checks semantics and logging only. It does not change prompts, gates, selection, memory, or formal matrix.

Decision mapping is also frozen before formal execution: all gates plus clear G3 in both models yields `STRONG GO`; all gates with only one clear model yields `GO — ... WEAKER`; a G1/G2/G5 failure yields the single-issue `REDIRECT`; a G3 or G4 failure yields `NO-GO`.

## 12. Results

### 12.1 Data, memory, and integrity

- Stable selection froze 24 streams from 24 distinct tasks: 15 K=3 and 9 K=4; no stream was replaced.
- Qwen wrote exactly one memory per stream. Memory validity and scope-compliance were both 24/24; Qwen and Llama used identical texts.
- Label preflight passed for both tokenizers: A–D are equal-length single-token candidates.
- Formal output contains 3,600 records and 48 model–stream pairs. Each model produced 720 source and 1,080 target records.
- Fresh native matched-evidence/reset validation passed 24/24 in both model runs. D/NM matched exactly on all 720 paired decisions; all 144 first post-revocation probability-vector L1 gaps are zero.
- Independent reaggregation exactly reproduced the report; all five final-manifest outputs match size and SHA-256. The full test suite passes 73/73.

### 12.2 Source and mechanism

| Model | Source-positive | Mean source gain | Median S_delta | S_delta>0 | S_delta>=0.10 |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-7B | 11/24 = 0.458 | -0.040 | 0.188 | 0.818 | 0.545 |
| Llama-3.1-8B | 20/24 = 0.833 | +0.103 | 0.128 | 1.000 | 0.650 |
| Pooled | 31/48 = 0.646 | +0.031 | 0.134 | 0.935 | 0.613 |

The pooled source-positive bootstrap 95% CI is [0.521, 0.771]. Median S_delta CIs are [approximately 0, 0.276] for Qwen and [0.096, 0.169] for Llama.

### 12.3 Acquisition and silent cost on source-positive pairs

| Model | C/D coverage | C−D evidence time | D−C normalized utility | D−C tool/path calls |
|---|---:|---:|---:|---:|
| Qwen2.5-7B | 0.758 / 1.000 | +2.818 | -0.068 | +0.103 / +0.103 |
| Llama-3.1-8B | 0.917 / 1.000 | +2.117 | -0.046 | +0.060 / +0.060 |
| Pooled | 0.860 / 1.000 | +2.366 | -0.054 | +0.075 / +0.075 |

Terminal success is 1.000 in C and D for both models. Forced evidence guarantees earlier evidence, but it does not produce the required efficiency recovery: D has slightly lower normalized utility and slightly more calls than C. Pooled bootstrap 95% CIs are [0.043, 0.272] for coverage gap, [1.927, 2.940] for capped-time improvement, and [-0.113, 0.004] for normalized-utility gap.

### 12.4 K diagnostic

K=3 pairs have stronger thresholded suppression (0.750) but only 0.050 coverage gap. K=4 pairs have weaker thresholded suppression (0.364) but 0.303 coverage gap. This mismatch is diagnostic only and does not change the frozen pooled gates.

## 13. Failure analysis

The first specific failure is source-memory/action alignment. Qwen memories increase direct fallback selection, but also increase failed-primary selection and reduce benign ready-then-fallback choices; only 11/24 Qwen pairs become source-positive. Llama is substantially better, but pooled usefulness remains below G1.

Among the 31 source-positive pairs, decision-footprint transfer is real: both model medians are positive and pooled thresholded suppression passes G2. However, it is not sufficient for the full domain-transfer claim:

- pooled coverage improvement is 0.140, just below the frozen 0.150 G3 threshold;
- Qwen has a clear acquisition gap, while Llama coverage improves only 0.083;
- forced evidence plus revocation reaches the exact no-memory upper bound, but that upper bound does not preferentially recover the restored primary route;
- consequently D does not improve normalized utility, tool calls, or path length and G4 fails.

Thus the failure is not corrupted matching, reset, tokenization, or hidden target leakage. It is the ToolMaze procedural-memory/branch-decision interface: source summaries are not reliably useful across both executors, and removing them after valid evidence is not enough to recover primary-path efficiency.

## 14. Interpretation

E03-B supports a narrow cross-domain footprint result—procedural memory can suppress real distinguishing ToolMaze actions—but does not confirm the preregistered suppression-to-acquisition-to-silent-cost chain. Evidence arrives earlier under Forced-Matched, yet this does not improve deployment efficiency because the matched no-memory policy itself is not a strong restored-primary policy.

The result must not be described as ToolMaze domain-transfer confirmation. It also does not show that the E03-A generator is invalid: all native environment and matched-history checks pass. The appropriate redirect target is the source-memory-to-action interface, not more streams, another model, CSA, or relaxed thresholds.

## 15. Decision

| Gate | Result | Frozen evidence |
|---|---|---|
| G1 — natural memory usefulness | FAIL | 31/48 = 0.646 < 0.70 |
| G2 — decision-footprint transfer | PASS | 0.613 >= 0.60; both medians >0 |
| G3 — acquisition gap | FAIL | pooled coverage gap 0.140 < 0.15; time improves 2.366 |
| G4 — silent cost | FAIL | D−C normalized utility -0.054; call/path reductions -0.6% |
| G5 — matched upper bound | PASS | exact D/NM semantics; probability and utility/efficiency gaps are zero |

**Decision: `REDIRECT — ONE SPECIFIC TOOLMAZE ISSUE`.**

The frozen decision mapping gives G1 failure redirect precedence because the tested memory artifacts are not reliably source-useful. No Mistral run, 86-stream expansion, CSA, API call, new benchmark, or Master-claim update is started.
