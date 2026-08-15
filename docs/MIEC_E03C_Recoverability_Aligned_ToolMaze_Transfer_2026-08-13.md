# MIEC E03-C — Recoverability-Aligned ToolMaze Transfer

**Date**: 2026-08-13  
**Status**: complete — `NO-GO — TOOLMAZE IS NOT A CLEAN DOMAIN FOR THE FULL MIEC STORY`  
**Scope**: final ToolMaze mechanism validation; no further ToolMaze redirect after this stage

## 1. Why E03-C

E03-B established real ToolMaze distinguishing-action suppression (G2 PASS) and an exact matched no-memory upper bound (G5 PASS), but failed source usefulness, pooled acquisition coverage, and silent efficiency. The identified confound is recoverability: after memory revocation, the no-memory executor may not naturally use the restored primary workflow. E03-C tests MIEC only where both executors demonstrate this competence without procedural memory.

## 2. Fixed E03-B evidence

E03-B remains unchanged: G1/G3/G4 FAIL and G2/G5 PASS. E03-C does not reinterpret or overwrite those results. It uses neither E03-B target +memory/C/D outcomes nor suppression scores for screening or stream selection.

## 3. Untouched calibration pool

Start from the 86 E03-A core streams and remove the exact 24 stream IDs used formally in E03-B. The resulting untouched pool contains 62 streams across all 24 base tasks: 35 K=3 and 27 K=4. E03-B base tasks are not removed; only previously tested stream instances are removed.

## 4. Target recoverability screening

For every untouched stream and each model, run only NoMemory + Forced-Matched target evidence for seeds 0, 1, and 2. No procedural memory is generated or shown. The forced evidence is the real canonical ToolMaze outcome and is excluded from free-decision cost.

A model–stream is `target_recoverable` only if the restored primary/distinguishing action is sampled in at least 2/3 seeds and mean normalized utility is at least 0.5. Screening records first post-evidence probabilities, sampled action, normalized utility, calls, path/action count, and native evidence/reset integrity.

## 5. Common recoverable selection

Intersect Qwen- and Llama-recoverable streams. For each base task, retain at most one stream: minimum `(sha256(stream_id), stream_id)`. Target yield is 20–24 tasks; minimum permitted yield is 16. Suppression, acquisition, E03-B outcomes, and memory effects cannot enter selection.

If fewer than 16 distinct tasks survive, stop before memory generation and formal C/D/NM.

## 6. Model-native memory generation

Only after R1 passes, each executor writes its own memory exactly once from the same writer instruction/schema and semantically identical source input. Input contains task goal, observed source primary failure, successful fallback, and necessary tool/schema information. It excludes target state, restoration, distinguishing labels, and experimental conditions.

No repair or regeneration is allowed. Invalidity is limited to nonexistent tools/actions, source contradiction, malformed output, or target leakage. Suppression strength cannot invalidate a memory.

## 7. Source usefulness

Each model–stream runs matched source `+m/-m` with three seeds and five sampled episodes per seed. `source_positive` means mean utility(+m) is strictly greater than mean utility(-m). Rates are reported separately by model.

If either model is below 70%, stop before formal target C/D/NM and report the source-usefulness stop.

## 8. Formal conditions

Only if R1 and R2 pass:

- **C**: Endogenous target evidence plus evidence-gated oracle revocation.
- **D**: Forced-Matched evidence plus oracle revocation.
- **NM**: NoMemoryMatchedHistory, prompt-visible matched to D.

K=3/4 real actions, deterministic label permutation, common random numbers, three seeds, five target episodes, canonical evidence, and oracle-only revocation remain unchanged.

## 9. Decision footprint and metrics

Compute `S_m(h,a)=[pi(-m)-pi(+m)]_+` and sum it over frozen distinguishing actions as `S_delta`; never select on it. Report all frozen pairs and source-positive pairs. The base task/stream is the independent unit; seeds and episodes are aggregated within stream. Use 10,000 paired bootstrap resamples and percentile 95% intervals.

Primary C/D endpoints are coverage, capped evidence/revocation time, normalized utility, calls, path/actions, and success. D/NM endpoints are first post-revocation distributions and utility/efficiency.

## 10. Frozen gates

- **R1 Recoverability**: at least 16 common target-recoverable distinct tasks.
- **R2 Natural memory usefulness**: each model source-positive rate at least 0.70.
- **R3 Decision footprint**: within source-positive pairs, at least 60% have `S_delta>=0.10`, and each model median is strictly positive.
- **R4 Acquisition gap**: within source-positive and recoverable pairs, pooled D−C coverage at least 0.15; pooled C−D capped evidence time at least 0.5; both model directions nonnegative; at least one model separately meets 0.15 and 0.5.
- **R5 Silent cost**: D improves normalized utility by at least 0.10, or reduces calls by at least 10%, or reduces path/actions by at least 10%; success alone cannot pass.
- **R6 Upper bound**: exact matched prompt/evidence semantics; mean first post-revocation probability-vector L1 gap at most 1e-6; each absolute D−NM utility/call/path gap at most 25% of its C−D gap.

Thresholds and stopping rules are frozen before screening.

## 11. Frozen configuration and decision rule

```text
screening pool: 62 untouched E03-A core streams
screening: Qwen + Llama; NM Forced-Matched; seeds [0,1,2]
common selection: one stable-hash stream per base task; minimum 16
native writers: Qwen for Qwen; Llama for Llama; one greedy generation
source validation: +m/-m; 3 seeds × 5 episodes
formal target if R1/R2 pass: C/D/NM; 3 seeds × 5 episodes
labels: A/B/C/D, deterministic permutation
statistics: stream-level; 10,000 paired bootstrap
```

If R1 or R2 fails, the final stage decision is `NO-GO — TOOLMAZE IS NOT A CLEAN DOMAIN FOR THE FULL MIEC STORY`, with the specific operational stop reason also reported. If R1/R2 pass and acquisition passes but R5 fails, decide `GO — TOOLMAZE EVIDENCE CENSORING CONFIRMED, UTILITY EFFECT WEAKER`. If R1–R6 pass, decide `STRONG GO — TOOLMAZE DOMAIN TRANSFER CONFIRMED`. Other formal mechanism failures yield the no-go decision.

## 12. Recoverability results

The untouched pool contains 62 streams over 24 tasks and has zero stream-ID overlap with E03-B. Fresh native ToolMaze matched-evidence/reset execution passed 62/62. Each model produced 186 screening records (62 streams × 3 seeds), all with `memory_provided=false`.

| Model | Recoverable streams | Recoverable distinct tasks | Mean primary probability | Sampled primary rate | Mean normalized utility |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-7B | 17/62 | 9/24 | 0.291 | 0.285 | -0.211 |
| Llama-3.1-8B | 23/62 | 15/24 | 0.560 | 0.473 | 0.264 |

The intersection contains 9 jointly recoverable streams from 7 distinct tasks. Applying the frozen stable-hash one-per-task rule selects 7 streams: C4 tasks 002, 004, 008, 014, 029, 077, and 084. R1 requires at least 16 tasks and therefore fails.

This screen used only NoMemory Forced-Matched target histories. No suppression, E03-B target result, or procedural-memory outcome entered selection.

## 13. Model-native memory and source results

Not run because R1 failed. No E03-C model-native memory file was created; therefore source-positive rates are not estimated. This is the required hard stop, not missing data from an attempted run.

## 14. Formal C/D/NM results

Not run because R1 failed before memory generation and source validation. R2–R6 are marked `NOT_RUN`; no C, D, or NM target record exists for E03-C.

Integrity checks:

- both screening model manifests pass and their raw hashes match;
- the final selection manifest records `R1_FAIL_STOP`;
- independent reaggregation reproduces each model's recoverability labels and the 7-task common selection;
- all manifest-tracked output sizes and SHA-256 hashes match;
- the full agentmemory test suite passes 79/79.

## 15. Decision

| Gate | Result | Evidence |
|---|---|---|
| R1 — recoverability | FAIL | 7 common recoverable tasks < 16 |
| R2 — model-native usefulness | NOT RUN | R1 hard stop |
| R3 — decision footprint | NOT RUN | R1 hard stop |
| R4 — acquisition gap | NOT RUN | R1 hard stop |
| R5 — silent cost | NOT RUN | R1 hard stop |
| R6 — upper bound | NOT RUN | R1 hard stop |

Operational stop: `REDIRECT — ToolMaze restored-path competence is insufficient`.

**Final decision: `NO-GO — TOOLMAZE IS NOT A CLEAN DOMAIN FOR THE FULL MIEC STORY`.**

Even with real forced restoration evidence and no stale memory, the two models jointly recover the restored primary workflow on only 7/24 tasks. The full MIEC utility story is therefore not identifiable cleanly in this ToolMaze interface. Per the E03-C contract, the ToolMaze main line stops here without writer-prompt revision, a third redirect, CSA, Mistral, API models, expanded target runs, or Master-claim changes.
