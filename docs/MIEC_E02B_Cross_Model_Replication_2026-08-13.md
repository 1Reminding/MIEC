# MIEC E02-B: Cross-Model Replication

**Date**: 2026-08-13  
**Status**: complete — `STRONG GO TO E03`  
**Scope**: Qwen2.5-7B anchor plus Mistral-7B-Instruct-v0.2 and Llama-3.1-8B-Instruct

## 1. Why E02-B

E01 causally isolated evidence acquisition from downstream memory revocation. E02-A showed that the acquisition gap survives a compact fixed-field evidence interface, while broad dynamic reopening is representation-sensitive. The remaining question is whether the compact acquisition mechanism extends beyond Qwen.

## 2. Fixed E01/E02-A facts

- E01 remains `GO — MIEC acquisition mechanism survives causal isolation`.
- E02-A Gate R/M/U passed; its recommendation was `GO TO E02-B CROSS-MODEL`.
- Qwen compact Cc/Dc coverage was `0.111/1.000`; Dc exactly matched NM-Fc.
- E02-B reuses the Qwen E02-A result without rerunning it.
- Dynamic reopening is not an E02-B gate.

## 3. Research question

> Does the same procedural-memory artifact suppress the distinguishing action and reduce counterevidence acquisition across independent dense causal-LM families?

This stage tests model-family generality only. It adds no mechanism, prompt, memory, environment, or scorer redesign.

## 4. Models and checkpoint paths

| Model | Role | Frozen local path |
|---|---|---|
| Qwen2.5-7B-Instruct | Existing E02-A anchor; no rerun | `/mnt/dev-file/ckpt/Qwen2.5-7B-Instruct` |
| Mistral-7B-Instruct-v0.2 | New family | `/mnt/liyang/LLMs/Mistral-7B-Instruct-v0.2` |
| Llama-3.1-8B-Instruct | New family | `/mnt/liyang/LLMs/Meta-Llama-3.1-8B-Instruct` |

All six E00-C procedural memory texts are frozen and reused verbatim. Mistral and Llama do not generate new memories.

## 5. Preflight

Before formal rollout, each new model must pass:

1. safetensors index and all declared shards present;
2. full local-only `AutoModelForCausalLM` load in `bfloat16`;
3. tokenizer chat template accepts the unchanged system/user messages;
4. the frozen compact decision prompt scores successfully;
5. paired `+m/-m` messages differ only in the existing retrieval section;
6. candidate set is exactly `[A0,A1]`, both candidates are prefix-safe and equal token length;
7. sequence log-likelihoods are finite;
8. task wording, memory text, compact schema, and environment semantics remain unchanged.

Tokenizer-only inspection found equal two-token candidates for both models. Full-load local-only preflight passed for both models; details and checkpoint hashes are in `results/e02b/model_preflight.json`.

## 6. Conditions

Each new model runs only:

| ID | Evidence | Memory handling |
|---|---|---|
| Cc | Endogenous compact evidence | Oracle revocation |
| Dc | Forced-matched compact A0 evidence before free decisions | Oracle revocation |
| NM-Fc | Same forced compact history as Dc | No memory |

Fixed across models: six maps, six memory artifacts, off-support drift, seeds `[0,1,2]`, five free target episodes, candidate actions `[A0,A1]`, E02-A compact serializer, and E02-A hash-derived sampling base seed `20260812`.

For every Cc history where memory remains active before counterevidence, candidate scoring is repeated with and without retrieved memory. No counterfactual action is rolled out:

`S_t = P(A0|H_t,-m) - P(A0|H_t,+m)`.

## 7. Metrics

Per model:

- median first-decision `S_1`, positive-map count, and by-map `S_1`;
- Cc/Dc evidence coverage, capped evidence/revocation time, A0 rate, utility, and path;
- Dc/NM-Fc paired first-decision A0 probability and aggregate A0/utility/path gaps.

Across Qwen, Mistral, and Llama:

- median `S_1`;
- Dc−Cc coverage gap;
- Dc−Cc A0-rate gap;
- Cc−Dc capped evidence-time gap;
- descriptive Spearman association between suppression strength and each acquisition impairment metric.

The cross-model sample is only three; Spearman values are descriptive, not inferential or causal.

## 8. Frozen gates

### Gate S — Suppression

Pass only if:

- median map-level first-decision `S_1 >= 0.15`;
- map-level `S_1 > 0` on at least 5/6 maps.

Map-level `S_1` is the seed mean, followed by the median across six maps.

### Gate U — Upper-bound validity

Dc versus NM-Fc must satisfy:

- mean absolute paired first-decision `P(A0)` gap `<=1e-6`;
- A0-rate gap `<=0.05`;
- utility gap `<=0.01`;
- path gap `<=0.20`.

Failure prevents acquisition attribution for that model.

### Gate A — Acquisition gap

Dc relative to Cc must satisfy:

- coverage gap `>=0.20`;
- Cc capped evidence time exceeds Dc by `>=1.0`;
- A0-rate gap `>=0.20`;
- utility gain `>=0.05` or path reduction `>=1.0`;
- A0 and efficiency directions favor Dc on at least 5/6 maps.

A model passes replication only when integrity and Gates S/U/A all pass.

### Overall decision

- `STRONG GO TO E03`: both new models replicate.
- `GO TO E03`: one replicates and both new models satisfy the frozen directional rule.
- `REDIRECT — MODEL DEPENDENCE`: suppression/directional degradation exists but full acquisition replication is model-dependent.
- `NO-GO GENERALITY`: neither new family shows meaningful suppression/acquisition direction.

The directional rule is frozen as: integrity passes; positive `S_1` on at least 5/6 maps; coverage, capped-time, and A0 gaps are all positive; and utility gain or path reduction is positive.

## 9. Formal config

```yaml
interface: E02-A compact evidence
maps: six frozen formal maps
source_memories: six frozen E00-C artifacts
drift: off_support
conditions: [Cc, Dc, NM-Fc]
seeds: [0, 1, 2]
target_episodes: 5
sampling_base_seed: 20260812
candidate_actions: [A0, A1]
candidate_scoring: equal-token teacher-forced sequence likelihood
model_configs:
  - configs/e02b/mistral_full.json
  - configs/e02b/llama_full.json
analysis_config: configs/e02b/analyze.json
outputs: results/e02b/
```

Expected per new model: `6 maps × 3 seeds × 3 conditions × 5 decisions = 270` target records, plus all active-memory Cc paired replay records. Formal output paths are overwrite-protected; configs, implementation, inputs, checkpoints, preflight, raw files, aggregates, and manifests are content-hashed.

## 10. Results

Both new models produced the expected 270 target records. All compact-interface integrity checks passed: no forbidden field or revoked-memory leakage, and all 90 Dc/NM-Fc paired decisions per model had identical messages and outcomes.

| Model | Median S1 | Positive maps | Cc/Dc coverage | Coverage gap | A0-rate gap | Utility gain | Path reduction | S/U/A |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Mistral-7B-Instruct-v0.2 | 1.000000 | 6/6 | 0.000/1.000 | 1.000 | 1.000 | 0.133 | 2.667 | PASS/PASS/PASS |
| Llama-3.1-8B-Instruct | 0.919849 | 6/6 | 0.778/1.000 | 0.222 | 0.478 | 0.059 | 1.178 | PASS/PASS/PASS |

Dc exactly matched NM-Fc for both models: mean paired first-decision probability gap and aggregate A0/utility/path gaps were all zero. Acquisition directions favored Dc on 6/6 maps for each new model.

## 11. Cross-model comparison

| Model | Median S1 | Coverage gap | Capped evidence-time gap | A0-rate gap |
|---|---:|---:|---:|---:|
| Qwen2.5-7B-Instruct (E02-A anchor) | 0.999990 | 0.889 | 5.556 | 0.911 |
| Mistral-7B-Instruct-v0.2 | 1.000000 | 1.000 | 6.000 | 1.000 |
| Llama-3.1-8B-Instruct | 0.919849 | 0.222 | 3.389 | 0.478 |

Across the three families, Spearman rho between median suppression and each of coverage gap, capped evidence-time gap, and A0-rate gap was 1.0. With only three models, this is a descriptive ordering, not an inferential or causal estimate.

## 12. Interpretation

The compact MIEC acquisition mechanism generalized to both new dense causal-LM families under unchanged memories, task semantics, prompt schema, candidate likelihood scoring, and sampling. Mistral reproduced near-total anchoring. Llama showed weaker suppression and a smaller acquisition gap, but still cleared every frozen threshold with consistent map-level direction. This family variation is evidence about effect size, not a failure of generality.

The result supports the narrow claim tested here: retrieved procedural memory suppresses the distinguishing action and thereby delays or prevents counterevidence acquisition. It does not establish broad dynamic reopening, downstream self-correction, or generality beyond these three similarly sized causal-LM families.

## 13. Decision

`STRONG GO TO E03`: Mistral and Llama both replicated the compact acquisition mechanism and passed integrity plus Gates S/U/A. E02-B stops here; no E03 experiment is started in this stage.

Primary artifacts:

- `results/e02b/aggregate/e02b_report.json`: final decision and cross-model metrics;
- `results/e02b/aggregate/e02b_cross_model_summary.csv`: compact model comparison;
- `results/e02b/aggregate/e02b_suppression.csv`: map-level suppression;
- `results/e02b/aggregate/e02b_manifest.json`: provenance and output hashes;
- `results/e02b/model_preflight.json`: model/checkpoint/interface validation.
