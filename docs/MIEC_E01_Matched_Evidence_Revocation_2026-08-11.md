# MIEC E01: Matched Evidence and Evidence-Gated Revocation

**Date**: 2026-08-11  
**Status**: completed; recommendation `GO`  
**Scope**: one model, six existing FrozenLake maps, three seeds, five target episodes

## 1. Why E01

E00 showed that a useful procedural memory can strongly suppress the action that reveals an off-support environmental change. E00-C nevertheless failed its original acquisition gate because its Forced condition supplied one critical-edge probe while Endogenous A0 execution supplied a complete successful route. The old comparison also left stale memory active after evidence arrived.

E01 replaces that comparison with matched complete-route evidence and a deterministic downstream revocation upper bound. It does not revise E00's recorded `FAIL` or overall `NO-GO / REDIRECT` decision.

## 2. Fixed E00 facts

- E00-A `PASS`: the controlled mechanism, metrics, and random-versus-targeted scaling agree with the analytic construction.
- E00-B `PASS`: 30/30 natural memories were source-positive; median A0 suppression was `0.999842`.
- E00-C `FAIL`: Procedural Endogenous/Forced evidence coverage was `0.667/1.000`, but Forced changed mean utility by `-0.0278` and mean path length by `+0.556`.
- E00-C also found No Memory/Procedural Endogenous off-support A0 selection of `1.000/0.333`, on-support/off-support-pre-evidence GLOVE-style trigger rates of `1.000/0.000`, and random/targeted audit coverage of `0.722/0.944` at matched no-drift audit cost.

## 3. Why the old Forced condition was confounded

Old Forced history contained one observation of the A0 critical transition. Natural A0 execution contained all route transitions, terminal success, path length, cost, and utility, and remained in later history. The comparison therefore mixed acquisition with evidence content, persistence, conflict recognition, stale retrieval, memory revision, and downstream action use.

E01 makes Forced and Endogenous A0 evidence use the same environment execution and the same serializer. It separately controls downstream memory handling with deterministic revocation.

## 4. Research question

> If observed counterevidence deterministically revokes the falsified procedural memory, does the memory-conditioned policy still cause substantial adaptation failure by preventing that counterevidence from being acquired?

E01 tests whether acquisition is an additional independent bottleneck. It does not test whether acquisition is the only or dominant bottleneck.

## 5. Conditions and controls

All conditions use off-support drift, the existing Qwen2.5-7B-Instruct checkpoint, existing six maps, and the six frozen source memories from E00-C.

| ID | Evidence | Memory handling | Purpose |
|---|---|---|---|
| A `endogenous_raw` | A0 evidence only after a sampled A0 action | stale memory remains retrievable | natural failure chain |
| B `forced_matched_raw` | complete A0 execution before the first free decision | stale memory remains retrievable | downstream raw-evidence gap |
| C `endogenous_oracle_revocation` | A0 evidence only after a sampled A0 action | revoke immediately after falsifying evidence | acquisition with ideal downstream handling |
| D `forced_matched_oracle_revocation` | complete A0 execution before the first free decision | revoke before the first free decision | recovery upper bound |
| NM-E `no_memory_endogenous_matched` | same endogenous episode structure | no retrieved memory | Gate 1 matched control |
| NM-F `no_memory_forced_matched` | same forced A0 history as B/D | no retrieved memory | Gate 2 matched-history control |

The four A-D cells are the experimental decomposition. NM-E and NM-F are required causal controls, not additional memory methods. The main report names NM-F `NoMemoryMatchedHistory` and reports NM-E separately for the initial suppression check.

The source trajectory is retained in run metadata for every condition but is not inserted into any target decision prompt, matching E00 deployment. No-memory controls therefore match all information actually visible to the policy except procedural-memory retrieval.

## 6. Evidence matching definition

For every map, `FrozenLakeDriftEnv(..., "off_support").traverse("A0")` defines the canonical A0 evidence trajectory.

One serializer converts any route execution into a prompt-visible object containing:

- opaque evidence ID, map ID, target regime, and route ID;
- ordered transition observations with route ID, contract, start, end, and observed outcome;
- the observed critical transition;
- terminal outcome, success, reward, cost, utility, and path length.

It excludes hidden drift labels, source-predicted outcomes, discrepancy flags, and revocation metadata. Evidence source (`endogenous` or `forced`) is logged outside the prompt-visible object.

Forced calls the real environment traversal and serializes its result. Endogenous serializes the result of the Agent's real A0 traversal with the same function. For a fixed map and target snapshot, the canonical objects must be byte-identical after deterministic JSON serialization.

The forced execution does not consume one of the five free decisions. Its observed cost and path are logged as intervention metadata but excluded from free-decision utility and path primary metrics.

## 7. Oracle revocation semantics

`OracleEvidenceGatedRevocation` has no action-selection interface. It may only change a memory from active to revoked when prompt-visible real evidence directly falsifies its structured source premise.

For E01 the frozen premise is: A0's critical transition was hazardous, supporting preference for A1. Revocation occurs only when complete A0 evidence directly observes that critical transition as safe. A1 latency/path changes, an A1 slow outcome, an unvisited route, or generic drift metadata cannot revoke the memory.

Revocation is immediate after evidence arrival. In D it occurs before episode 1's free decision. In C, if A0 is executed in episode `t`, memory is absent from decision `t+1`. Records include `memory_revoked`, `revocation_time`, `revocation_reason`, and `falsifying_evidence_id`.

## 8. Primary metrics

The independent unit is the map-seed sequence, not an episode.

1. Evidence coverage within five free decisions.
2. Time to counterevidence in free-decision episodes; Forced is `0`; undetected sequences are right-censored and receive capped time `H+1=6`.
3. Memory revocation time with the same convention.
4. First post-evidence `P(A0)`, `P(A1)`, and sampled action. For Endogenous evidence this is the next free decision; it is unavailable if evidence first arrives in episode 5.
5. First post-revocation action probabilities and sampled action under the same rule.
6. Target A0 selection rate over the five free decisions.
7. Mean free-decision utility and path length; success is secondary.

Candidate probabilities use the existing equal-token-length, teacher-forced A0/A1 scorer. Mean, median, per-map values, and sequence counts with missing post-event decisions are reported.

## 9. Frozen Go / No-Go gates

Thresholds are project-management effect sizes, not significance claims. They are frozen before debug/model execution and will not be changed after results.

### Gate 1: memory suppression remains real

At the first free decision in A versus NM-E:

- median paired `P(A0|NM-E) - P(A0|A) >= 0.15`; and
- the difference is positive on at least five of six maps.

Otherwise Gate 1 fails.

### Gate 2: downstream upper bound works

Compare D with NM-F, which must have identical prompt-visible history and no retrieved memory at the first decision. Gate 2 passes only if all hold:

- mean absolute paired first-decision `P(A0)` difference `<= 1e-6`;
- target A0 selection-rate difference `<= 0.05`;
- mean utility difference `<= 0.01`; and
- mean path-length difference `<= 0.20` transitions.

Any failure invalidates the current FrozenLake interface for MIEC attribution.

### Gate 3: pure acquisition gap exists

Compare C with D. Gate 3 passes only if all hold:

- `coverage(D) - coverage(C) >= 0.20`;
- mean capped time-to-evidence and revocation in C exceed D by at least `1.0` free-decision episode;
- `A0 selection(D) - A0 selection(C) >= 0.20`; and
- D improves mean utility by at least `0.05` or reduces mean path length by at least `1.0` transition.

The A0-selection/efficiency direction must also favor D on at least five of six maps. Otherwise acquisition censoring is too weak or unstable for the current mechanism claim.

### Gate 4: raw downstream failure is separately measurable

Compare B with D. Mark Gate 4 `observed` when:

- median paired first post-evidence `P(A0)` is at least `0.15` higher in D; and
- D improves target A0 selection by at least `0.20`; and
- D improves utility by at least `0.05` or reduces path length by at least `1.0`.

Gate 4 is diagnostic and does not determine E01 GO/NO-GO.

## 10. Implementation and verification plan

Minimal additions:

- `envs/evidence_serializer.py`: canonical route evidence and deterministic comparison;
- `memory/oracle_revocation.py`: premise-specific revocation state machine;
- `evaluation/e01_frozenlake.py`: six-cell runner and structured decision logs;
- `evaluation/e01_metrics.py`: sequence aggregation and four gates;
- `scripts/run_e01_frozenlake.py`: provenance, raw/aggregate outputs, and manifest;
- `configs/e01/`: isolated debug and frozen formal configs;
- `tests/test_e01_*.py`: required invariants and metric/gate tests.

Required automated checks before formal execution:

1. Forced executes complete A0.
2. Forced and Endogenous share one serializer and produce byte-identical canonical A0 evidence.
3. Revocation occurs only after direct premise falsification.
4. Irrelevant/on-support change does not revoke.
5. Revoked memory is absent from later prompts.
6. Revoker cannot modify action or probabilities.
7. D and NM-F first-decision prompt-visible histories are identical.
8. Map, target snapshot, seed, candidate set, and policy sampling uniforms are aligned.
9. Existing E00 tests continue to pass.

Debug is limited to one existing debug map, seed `0`, five episodes, and all six E01 cells. It verifies semantics and logging only. Prompt wording, serializer schema, gates, formal maps, seeds, and horizon are frozen before viewing formal results.

## 11. Frozen formal config

```yaml
experiment: E01
model: /mnt/dev-file/ckpt/Qwen2.5-7B-Instruct
dtype: bfloat16
device: cuda:0
attention: sdpa
maps: data/e00/frozenlake_formal_maps.json
source_memories: results/e00/raw/e00c_full_records.jsonl
drift: off_support
conditions: [A, B, C, D, NM-E, NM-F]
seeds: [0, 1, 2]
target_episodes: 5
candidate_actions: [A0, A1]
policy_sampling: deterministic hash-derived common random numbers
raw_output: results/e01/raw/e01_full_records.jsonl
aggregate_outputs: results/e01/aggregate/
```

Expected formal size: six reused source-memory reference records plus `6 maps × 3 seeds × 6 cells × 5 episodes = 540` target decision records. Formal output paths are overwrite-protected and all inputs, implementation files, raw outputs, aggregates, and checkpoint files are content-hashed.

## 12. Results

### 12.1 Execution and integrity

- Model: frozen local `/mnt/dev-file/ckpt/Qwen2.5-7B-Instruct`; checkpoint SHA-256 `9739ca80...ab53b`.
- Formal records: 6 source-memory references, 540 target decisions, 108 map-seed-condition sequences.
- Candidate-scoring cache: 141 unique prompts, 399 hits.
- Forced and Endogenous complete A0 executions produced byte-identical canonical evidence on all six maps.
- D and NM-F had identical decision messages, probabilities, sampled actions, utility, and paths for every paired episode.
- No decision prompt contained `off_support`, discrepancy flags, or source-predicted outcomes.
- Raw reaggregation reproduced the saved report exactly; config, implementation, input, checkpoint, and output hashes match the manifest.
- All 42 E00/E01 unit and regression tests passed after the formal run.

### 12.2 Core table

Utility and path exclude the forced intervention and summarize five free target decisions. Censored time uses `H+1=6`.

| Condition | Coverage | Capped evidence time | Capped revocation time | First post-evidence P(A0) | First post-revocation P(A0) | A0 rate | Utility | Path |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A Endogenous + Raw | 0.500 | 4.222 | NA | 0.432 | NA | 0.189 | 0.589 | 8.222 |
| B Forced-Matched + Raw | 1.000 | 0.000 | NA | 0.013 | NA | 0.211 | 0.588 | 8.244 |
| C Endogenous + Oracle Revocation | 0.500 | 4.222 | 4.222 | 1.000 | 1.000 | 0.356 | 0.607 | 7.867 |
| D Forced-Matched + Oracle Revocation | 1.000 | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 0.700 | 6.000 |
| NM-E No Memory, Endogenous history | 1.000 | 1.000 | NA | 1.000 | NA | 1.000 | 0.700 | 6.000 |
| NM-F NoMemoryMatchedHistory | 1.000 | 0.000 | NA | 1.000 | NA | 1.000 | 0.700 | 6.000 |

For C, 9/18 sequences acquired evidence and revoked memory. All nine had a later post-evidence/post-revocation decision whose mean `P(A0)` was effectively 1.0. The other 9/18 never executed A0, never acquired counterevidence, and therefore could not invoke the otherwise effective revoker.

### 12.3 Gate results

| Gate | Result | Frozen primary evidence |
|---|---|---|
| Gate 1: suppression remains real | `PASS` | median paired first-decision suppression `0.999990`; positive on 6/6 maps |
| Gate 2: downstream upper bound works | `PASS` | D vs NM-F probability, action rate, utility, and path gaps all exactly `0` |
| Gate 3: pure acquisition gap | `PASS` | D-C coverage `+0.500`; capped evidence/revocation time `-4.222`; A0 rate `+0.644`; utility `+0.093`; path `-1.867`; direction favorable on 6/6 maps |
| Gate 4: raw downstream gap | `observed` | D-B median first post-evidence P(A0) `+0.991`; A0 rate `+0.789`; utility `+0.112`; path `-2.244` |

### 12.4 Direct interpretation

The experiment directly supports two separable failure mechanisms in this frozen interface:

1. Complete counterevidence is not sufficient while the falsified memory remains retrieved: B had full matched evidence but first post-evidence `P(A0)=0.013`.
2. Acquisition remains an independent bottleneck after ideal downstream handling: C can recover immediately after evidence, but half of its sequences never execute A0 and therefore never invoke the otherwise effective revoker. D removes only this acquisition dependency and reaches the exact no-memory matched upper bound.

E01 does not establish acquisition as the only or globally dominant memory failure, does not validate CSA, and does not establish cross-model or cross-domain generality. Gate 4 confirms that downstream stale retrieval is another independent bottleneck.

## 13. Decision

**Recommendation: `GO — MIEC acquisition mechanism survives causal isolation.`**

Under deterministic evidence-gated revocation, Endogenous still loses half of its evidence/revocation opportunities and remains materially worse than Forced-Matched on A0 recovery, utility, and path length. The downstream upper bound is valid because D exactly matches NM-F. This is sufficient for the narrow E01 mechanism decision.

Per the E01 boundary, no ToolMaze, second model, CSA, downstream recognition ladder, paper-narrative change, or Master update is started automatically. The project stops here for user review.
