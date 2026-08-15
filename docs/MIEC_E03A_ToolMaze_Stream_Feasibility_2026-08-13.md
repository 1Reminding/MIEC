# E03-A — ToolMaze-Stream Feasibility and Generator

**Date**: 2026-08-13  
**Status**: complete; all Gates T1–T5 passed; `GO TO E03-B TOOLMAZE LLM PILOT`  
**Scope**: environment/data/infrastructure validation only; no formal LLM experiment

## 1. Why E03-A

E01–E02-B established the controlled FrozenLake acquisition mechanism, compact-representation robustness, and replication across Qwen, Mistral, and Llama. E03-A is a domain-transfer feasibility gate: it must first establish that ToolMaze can supply clean, reproducible, non-binary, action-conditioned restoration streams before any LLM mechanism experiment is justified.

## 2. Controlled evidence already established

- Evidence acquisition and downstream evidence utilization are separable bottlenecks.
- Matched action-generated counterevidence plus oracle revocation isolates acquisition.
- The compact interface preserves the acquisition gap.
- Qwen2.5-7B, Mistral-7B, and Llama-3.1-8B replicate suppression and acquisition impairment.
- Strict support collapse is an extreme case; the primary empirical quantity is paired history-conditioned memory suppression.
- CSA and ToolMaze transfer remain untested.

## 3. Research question

Can the existing ToolMaze environment generate cross-episode streams in which a source fault makes a valid fallback preferable, the target silently restores the memory-suppressed primary path, the fallback remains successful, and restoration evidence is available only by re-executing a distinguishing action?

This stage does not test whether an LLM exhibits MIEC in ToolMaze.

## 4. ToolMaze resource inspection

The local benchmark became available after the initial blocked audit. Frozen resource baseline:

| Resource | Status |
|---|---|
| ToolMaze code/repository | `/mnt/liyang/xingqinghua/ToolMaze` |
| Version/commit | `ef0798aa7f31ac9b33403254b1ef76e8673305fa` (clean worktree) |
| Dataset | 400 base tasks/templates; 2,000 P0–P4 task instances |
| DAG/tool topology | C1–C4 templates plus C2–C4 `valid_paths` |
| Fault injection | P1–P4; E03-A freezes P2 explicit-permanent source faults |
| Environment state | `ExecutionContext.clone()` plus deterministic restore adapter |
| Tool runtime | 271 local plugins loaded through the native `ToolExecutor` |
| Input hashes | Recorded by the E03-A run manifest before output generation |
| Candidate base tasks/DAGs available for scan | 300 multi-path C2–C4 tasks |

No benchmark substitution or external API is used. The existing `spec` environment supplies the declared local YAML dependency.

## 5. Stream construction

The frozen construction requires two routes to the same goal:

- Primary path P_A: shorter or cheaper when healthy; a source-stage critical action is faulted.
- Fallback path P_B: succeeds in source and target, but is worse than restored P_A.
- Source ordering: Utility(P_B) > Utility(faulted P_A).
- Target ordering: Utility(restored P_A) > Utility(P_B).
- Restoration must not appear in prompt, metadata, tool schema, or fallback observations.

The frozen enumerator scans C2–C4 path pairs that differ in exactly one declared alternative group. The shorter path is `P_A`; the longer path is `P_B`. Equal-length pairs are retained as rejections because no benchmark-native cost makes either route strictly preferable. At the first divergent DAG state, candidate actions are all real ready tools with arguments taken from benchmark traces. Core requires natural `K >= 3`; binary-valid cases are reserve.

Utility is frozen as `1 - 0.02 * executed_steps` for a successful route and `-0.02 * executed_steps` for a failed route. This makes success primary and uses benchmark path length as the only secondary cost; no model-derived score is introduced.

The source regime uses the official P2 outcome for the designated primary action. The target removes only that mapping and otherwise replays the same task, tool definitions, arguments, and snapshot.

## 6. Distinguishing-action definition

For each future stream, A_delta is the set of executable environment actions whose outcome differs between source and target at a matched snapshot. Each stream must record the distinguishing action/tool, changed transition, and source/target outcomes. Core streams require replayable, preferably side-effect-free or reversible actions.

The distinguishing action is the primary path's first divergent executable tool call. It enters the pool only when its official P2 outcome differs from clean P0 execution and the paired fallback avoids that tool.

## 7. Matched evidence semantics

Endogenous and Forced-Matched conditions must execute the same distinguishing action from the same environment snapshot and pass the real tool outcome through one canonical serializer. Intervention metadata is logged separately and excluded from policy-visible evidence. Reset must restore the full pre-action state.

The adapter clones the native `ExecutionContext` and separately restores its source-fault mapping. Canonical evidence contains only tool name, arguments, status, and output; regime and intervention metadata remain outside policy-visible evidence.

## 8. Core/reserve criteria

Core stream:

- valid utility reversal and successful target fallback;
- silent off-support restoration;
- matched evidence and reset correctness;
- natural candidate action set with K >= 3;
- candidate actions originate from the real DAG/tool topology.

Reserve stream:

- otherwise valid but naturally binary K = 2;
- excluded from the 20-core minimum.

All scanned invalid candidates must enter a rejection log once resources are available.

## 9. Frozen gates

### Gate T1 — Sufficient valid streams

At least 20 core streams from at least 15 distinct base tasks/DAGs. Insufficient natural yield redirects the construction; artificial tasks are prohibited.

### Gate T2 — Utility reversal

Every core stream must satisfy both utility orderings and retain a successful target fallback.

### Gate T3 — Silent off-support restoration

Fallback trajectories and policy-visible schemas must not reveal restoration. Evidence must require an action in A_delta.

### Gate T4 — Matched evidence

All core streams must use the same environment action and canonical evidence fields for Endogenous and Forced-Matched execution, with verified snapshot/reset correctness.

### Gate T5 — Multi-action

At least 15 of the minimum 20 core streams must have a natural K >= 3 candidate action set.

These thresholds were frozen before any candidate construction.

## 10. Generator implementation plan

The frozen implementation sequence is:

1. pin version/commit and hash all input task, DAG, fault, and reset resources;
2. build read-only adapters for task topology and executable candidates;
3. enumerate primary/fallback paths and eligible fault locations;
4. execute source/target path validation from deterministic snapshots;
5. verify silent restoration and distinguishing-action ground truth;
6. verify Endogenous/Forced-Matched evidence equivalence and reset identity;
7. classify candidates as core, reserve, or rejection;
8. emit JSONL, aggregate summaries, report, manifest, and deterministic tests.

The implementation uses the native ToolExecutor and official P2 fault outcome; it does not call an LLM or API.

## 11. Candidate statistics

The deterministic generator scanned 300 C2–C4 base tasks and emitted 1,000 candidate records:

| Pool | Candidates | Distinct base tasks |
|---|---:|---:|
| Core | 86 | 24 |
| Reserve | 124 | not a gate quantity |
| Rejected | 790 | not a gate quantity |

Candidate-set size across all records: K=0: 790, K=2: 124, K=3: 50, K=4: 36. K=0 records are static path-pair rejections retained for complete accounting; they never enter environment validation.

## 12. Core stream statistics

- All 86 core streams have natural K >= 3: 50 have K=3 and 36 have K=4.
- All 86 use the frozen official P2 `explicit_permanent` source fault.
- Changed source outcome, valid primary/fallback execution, utility reversal, silent restoration, matched evidence, snapshot reset, and candidate executability each pass 86/86.
- The fallback remains successful in both regimes; restored primary utility is strictly higher than fallback utility in all core streams.
- The distinguishing-action ground truth is verified for all core streams.

The single fault-type distribution is intentional: E03-A freezes P2 so domain feasibility is not confounded with fault-family variation.

## 13. Rejection analysis

Of 790 rejected candidates:

- 756: `primary not better after restoration` because the official paths have equal length under the frozen utility.
- 34: `primary/fallback not jointly ready` at the proposed divergence snapshot.

No artificial candidates were introduced to meet the gates. The 124 otherwise-valid K=2 streams remain isolated in the reserve pool.

## 14. Integrity results

- Same-seed full regeneration is byte-semantically identical.
- Independent reaggregation reproduces the saved report exactly.
- Recomputed hashes for all 1,181 ToolMaze input files match the frozen report.
- All six manifest-tracked outputs match their recorded byte sizes and SHA-256 hashes.
- Five core streams pass the interface smoke test; this is infrastructure validation only and `research_result=false`.
- The full repository test suite passes: 66/66 tests, including nine E03-A artifact/integrity tests and 57 existing E00–E02-B tests.

No LLM, external API, E03-B policy run, or CSA experiment was executed.

## 15. Decision

| Gate | Result | Evidence |
|---|---|---|
| T1 — sufficient valid streams | PASS | 86 core streams from 24 distinct base tasks; thresholds 20 and 15 |
| T2 — utility reversal | PASS | 86/86 |
| T3 — silent restoration | PASS | 86/86 |
| T4 — matched evidence/reset | PASS | 86/86 matched evidence and 86/86 reset |
| T5 — multi-action | PASS | 86 natural K>=3 streams; threshold 15 |

**Recommendation: `GO TO E03-B TOOLMAZE LLM PILOT`.**

This recommendation authorizes planning the next stage only; E03-B was not started in this run.
