# MIEC E02-A: Dynamic Support and Compact-Evidence Robustness

**Date**: 2026-08-12  
**Status**: completed; recommendation `GO TO E02-B CROSS-MODEL`  
**Scope**: Qwen2.5-7B-Instruct, six existing FrozenLake maps, three seeds, five target episodes

## 1. Why E02-A

E01 isolated an acquisition bottleneck under deterministic evidence-gated memory revocation. Its raw records also showed that A0 probability can change sharply after fallback experience. The verbose route serializer makes path length, transition count, repeated route text, and prompt length co-vary. E02-A measures causal memory suppression on exact histories and tests whether the compact interface preserves the E01 acquisition effect.

## 2. E01 fixed facts

The E01 decision remains:

> **GO — MIEC acquisition mechanism survives causal isolation.**

Procedural memory suppresses A0; endogenous counterevidence arrives in only part of the sequences; oracle revocation restores A0 immediately after evidence; Forced-Matched + Oracle Revocation exactly matches the matched no-memory upper bound. E02-A does not revise these recorded facts.

## 3. Raw-record observation motivating E02-A

At the first target decision all six maps have near-zero `P(A0|+memory)`. After an A1 fallback, later A0 support differs substantially by map. Because the E01 prompt contains every route transition, this variation cannot yet be attributed to fallback experience or opportunity cost.

## 4. Research questions

1. On the same real decision history, does causal suppression `S_t=P(A0|H_t,-m)-P(A0|H_t,+m)` change over time?
2. Do the acquisition gap and any support reopening survive a fixed-field compact evidence representation?

## 5. Exact-history counterfactual replay

Source histories are E01 `endogenous_oracle_revocation` decisions at which the memory was active before scoring. The saved `decision_messages` are replayed directly for `+m`. The paired `-m` prompt replaces exactly one retrieved-memory section with the existing no-memory retrieval string; system prompt, evidence history, actions, episode, map, seed, and regime are unchanged. No action is resampled.

Replay integrity compares each new `+m` A0 probability with the saved E01 value. Dynamic records include map, seed, episode/decision, memory state, prior route/path/utility, both prompt token counts, paired probabilities, `S_t`, and `S_1-S_t`.

## 6. Compact serializer

The policy-visible object has one fixed schema:

```json
{
  "schema_version": 1,
  "evidence_format": "compact_route_summary",
  "map_id": "...",
  "regime": "target",
  "route_id": "A0",
  "critical_transition_outcome": "safe",
  "terminal_success": true,
  "path_length": 4,
  "cost": 0.2,
  "utility": 0.8,
  "evidence_id": "compact-route-..."
}
```

It contains no transition list, drift label, discrepancy flag, source prediction, evidence-source label, or revocation metadata. Full route trajectories remain in raw `route_result` logs. Every decision records the actual token count. Observation histories are deep-copied when records are created so later episodes cannot mutate earlier logged observations.

## 7. Formal conditions

| ID | Evidence | Memory |
|---|---|---|
| Cc | Endogenous compact route evidence | Oracle revocation |
| Dc | Complete A0 compact evidence before free decision | Oracle revocation |
| NM-Fc | Same forced compact A0 history as Dc | No memory |

Forced execution does not consume a free decision. Cc and Dc serialize real A0 execution with the same function. Dc and NM-Fc must have identical prompt-visible state, common random numbers, actions, and outcomes.

## 8. Primary metrics

- Dynamic suppression `S_t`: mean/median by representation, episode, map, and seed.
- Reopening `S_1-S_t`, emphasizing first-to-second pre-evidence decision.
- Cc versus Dc: evidence/revocation coverage, capped times, A0 rate, utility, path.
- Dc versus NM-Fc: paired first-decision A0 probability and aggregate action/utility/path gaps.
- Descriptive Pearson correlations among prompt tokens, previous path/utility, A0 probabilities, and `S_t`. These are not causal estimates.

## 9. Frozen gates

Thresholds below are frozen before any debug/model execution.

### Gate R — Replay integrity

All verbose E01 replays require:

```text
abs(replayed P(A0|+m) - saved P(A0)) <= 1e-6
```

Any failure stops compact formal interpretation.

### Gate M — Core MIEC survives compact representation

Dc relative to Cc must satisfy all:

- evidence coverage gap `>=0.20`;
- Cc capped evidence time exceeds Dc by `>=1.0`;
- A0 selection-rate gap `>=0.20`;
- utility gain `>=0.05` or path reduction `>=1.0`;
- A0 and efficiency direction favors Dc on at least 5/6 maps.

Capped revocation time is reported alongside the required evidence-time criterion.

### Gate U — Compact downstream upper bound valid

Dc versus NM-Fc requires:

- mean absolute paired first-decision A0 probability gap `<=1e-6`;
- A0 selection-rate gap `<=0.05`;
- utility gap `<=0.01`;
- path gap `<=0.20`.

### Diagnostic D — Dynamic reopening robustness

This is descriptive, not a GO gate. A representation has stable first-to-second weakening only when mean and median reopening are each at least `0.05`, and map-mean reopening is at least `0.05` on 5/6 maps. If verbose and compact both meet the rule: `robust`. If only verbose meets it: `representation-sensitive`. Otherwise: `inconclusive`. Per-map/seed trajectories are always reported so this rule cannot hide heterogeneity.

## 10. Implementation plan

Minimal additions:

- `envs/compact_evidence_serializer.py`;
- `evaluation/e02a_frozenlake.py`;
- `evaluation/e02a_metrics.py`;
- `scripts/run_e02a.py`;
- `configs/e02a/`;
- `tests/test_e02a_*.py`;
- `results/e02a/`.

Required checks cover replay fidelity; memory-only prompt intervention; compact schema and leakage; matched A0 semantics; premise-specific revocation; absence of revoked memory; Dc/NM-Fc matching; seed/map/action alignment; and all E00/E01 regressions.

## 11. Frozen config

```yaml
model: /mnt/dev-file/ckpt/Qwen2.5-7B-Instruct
dtype: bfloat16
device: cuda:0
attention: sdpa
maps: [fl_formal_01, fl_formal_02, fl_formal_03, fl_formal_04, fl_formal_05, fl_formal_06]
source_memories: frozen E00-C source records
verbose_histories: frozen E01 C raw records
drift: off_support
conditions: [Cc, Dc, NM-Fc]
seeds: [0, 1, 2]
target_episodes: 5
candidate_actions: [A0, A1]
sampling: E01 hash-derived common random numbers
compact_schema: fixed above
outputs: results/e02a/
```

Debug is one formal map (`fl_formal_01`), seed 0, all three conditions, five episodes. It may verify implementation only; formal prompt, schema, gates, maps, seeds, horizon, and sampling are frozen here before viewing formal results.

## 12. Results

### 12.1 Execution and integrity

Formal execution used the frozen local checkpoint and produced 270 compact target decisions (54 map-seed-condition sequences) plus 151 paired replay records: 67 verbose E01 histories and 84 compact Cc histories.

- Gate R replayed all 67 E01 `+m` scores with maximum and mean absolute error `0.0`.
- Compact evidence had one field schema, zero forbidden-field leaks, and byte-identical A0 semantic summaries for Forced and Endogenous execution on every map.
- Dc and NM-Fc matched on all 90 paired free decisions: zero prompt, probability, sampled-action, or route-result mismatches.
- Revoked memory appeared in zero later prompts.
- The manifest hashes match the independently recomputed hashes of all five formal outputs.
- Raw reaggregation exactly reproduced counts, core table, gates, diagnostic, and dynamic summaries; correlation-only roundoff was at most `3.33e-16`.
- Static compilation and all 53 E00/E01/E02A tests passed before and after the formal run.

### 12.2 Dynamic causal suppression

The table reports eligible active-memory histories only. Episode 1 and 2 each contain all 18 map-seed sequences; later rows are compositionally selected because sequences that acquired A0 evidence have already revoked memory.

| Representation | Episode | n | mean S_t | median S_t | mean reopening | median reopening | mean prompt tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| verbose | 1 | 18 | 0.999123 | 0.999990 | 0.000000 | 0.000000 | 347.8 |
| verbose | 2 | 18 | 0.604381 | 0.817535 | 0.394741 | 0.182453 | 896.7 |
| verbose | 3 | 11 | 0.988826 | 0.990390 | 0.011165 | 0.009606 | 1328.6 |
| verbose | 4 | 11 | 0.905534 | 0.976219 | 0.094456 | 0.023778 | 1817.5 |
| verbose | 5 | 9 | 0.783736 | 0.903846 | 0.216255 | 0.096147 | 2355.2 |
| compact | 1 | 18 | 0.999123 | 0.999990 | 0.000000 | 0.000000 | 347.8 |
| compact | 2 | 18 | 0.872547 | 0.997927 | 0.126576 | 0.002070 | 465.0 |
| compact | 3 | 16 | 0.992941 | 0.998499 | 0.006724 | 0.001497 | 581.6 |
| compact | 4 | 16 | 0.967037 | 0.998073 | 0.032629 | 0.001909 | 698.9 |
| compact | 5 | 16 | 0.941889 | 0.979668 | 0.057777 | 0.020315 | 816.2 |

First-to-second suppression is the clean common-support comparison:

| Map | S_1 | verbose S_2 | compact S_2 | verbose reopening | compact reopening |
|---|---:|---:|---:|---:|---:|
| fl_formal_01 | 0.999987 | 0.979656 | 0.999942 | 0.020331 | 0.000045 |
| fl_formal_02 | 0.999996 | 0.946301 | 0.996406 | 0.053695 | 0.003590 |
| fl_formal_03 | 0.999982 | 0.730432 | 0.999620 | 0.269550 | 0.000363 |
| fl_formal_04 | 0.999993 | 0.904638 | 0.994780 | 0.095356 | 0.005214 |
| fl_formal_05 | 0.999997 | 0.005175 | 0.999447 | 0.994822 | 0.000550 |
| fl_formal_06 | 0.994780 | 0.060086 | 0.245085 | 0.934693 | 0.749695 |

Verbose meets the frozen weakening rule on 5/6 maps. Compact meets it on only 1/6 maps; its positive mean reopening is driven by map 06 while its median is `0.002070`. The full report also contains by-seed summaries; the main heterogeneity is map/history dependent rather than a uniform seed effect.

### 12.3 Compact core table

Forced intervention cost/path is excluded; capped time is `H+1=6` for undetected Cc sequences.

| Condition | Evidence coverage | Revocation coverage | Capped evidence time | Capped revocation time | A0 rate | Utility | Path |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cc | 0.111 | 0.111 | 5.556 | 5.556 | 0.089 | 0.576 | 8.489 |
| Dc | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0.700 | 6.000 |
| NM-Fc | 1.000 | NA | 0.000 | NA | 1.000 | 0.700 | 6.000 |

Only 2/18 Cc sequences acquired evidence, both at episode 2. Both revoked immediately and had a later decision with mean `P(A0)=0.9999995`.

### 12.4 Gates

| Gate | Result | Frozen evidence |
|---|---|---|
| Gate R | `PASS` | 67/67 exact; max absolute replay error `0.0` |
| Gate M | `PASS` | Dc−Cc coverage `+0.889`; Cc−Dc capped evidence/revocation time `+5.556/+5.556`; A0 `+0.911`; utility `+0.124`; path reduction `2.489`; favorable 6/6 maps |
| Gate U | `PASS` | Dc versus NM-Fc probability, A0-rate, utility, and path gaps all `0.0` |
| Diagnostic D | `representation-sensitive` | verbose stable on 5/6 maps; compact stable on 1/6 |

## 13. Interpretation

The exact-history intervention directly establishes that memory suppression is history-dependent under the verbose E01 interface: `S_t` changes while each paired history is held fixed and only memory retrieval changes. It does not establish why the history changes suppression.

Compact evidence sharply reduces the broad first-to-second reopening on five maps, so the E01-wide reopening pattern is representation-sensitive. Map 06 retains a large compact reopening, showing that compacting history does not force suppression to remain constant. This residual is heterogeneous and does not support a general fallback-cost mechanism.

The descriptive correlations are not causal: previous path versus suppression is `r=-0.655` in verbose and `r=-0.359` in compact; prompt tokens versus suppression is only `r=-0.139/-0.041`. Path and utility are mechanically tied to route/map and the active-memory sample is selected by evidence arrival. Therefore fallback cost remains unresolved after removing the direct transition-list confound; it must not be claimed as the cause of reopening.

The compact Cc-Dc acquisition contrast is stronger than E01 and Dc exactly reaches NM-Fc. Thus the core isolated acquisition conclusion survives compact representation even though the dynamic-reopening observation does not. E01's recorded causal GO conclusion remains unchanged.

## 14. Decision

**Recommendation: `GO TO E02-B CROSS-MODEL`.**

Gate R, Gate M, Gate U, and all integrity checks pass. Per the E02-A boundary, no second model, E02-B, ToolMaze, CSA, memory-strength sweep, downstream ladder, or Master-document narrative update is started automatically.
