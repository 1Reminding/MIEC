# MIEC E07 — LLM-Untouched Long-Horizon ToolSandbox Confirmation

**Status:** reviewer-driven post-closure stress test  
**Date:** 2026-08-15  
**Purpose:** strengthen external validity and long-horizon evidence without reopening CSA/method development.

This experiment is the **only additional planned empirical stage** after E06-A.  
After E07, stop new experiments and move to paper consolidation.

## 0. Fixed prior conclusions

Read first:

- `MIEC_MASTER_v1.6_0814.md`
- E04-A ToolSandbox stage doc/report
- E05-A Oracle Targeted Audit stage doc/report
- E06-A Generic Defense Tradeoff stage doc/report
- E03-D ToolSandbox feasibility manifests/candidate files

Do not rerun E00–E06.

Fixed facts:

1. controlled MIEC acquisition mechanism is established;
2. E04-A confirms realistic ToolSandbox suppression + acquisition impairment on a recoverability-eligible set;
3. E04-A is **not** an untouched holdout;
4. stable realistic silent utility harm is not established;
5. CSA practical method line is closed;
6. E06-A shows generic mitigation tradeoff but no low-overhead universal fix.

E07 answers only:

> **Does memory-conditioned evidence censoring replicate on a new LLM-untouched ToolSandbox set without recoverability filtering, and does the evidence-acquisition delay persist over a 20-episode horizon?**

## 1. Do not modify Master before the experiment

Keep `MIEC_MASTER_v1.6_0814.md` unchanged during E07.

Create:

`docs/MIEC_E07_Untouched_LongHorizon_ToolSandbox_2026-08-15.md`

Label E07 explicitly as:

> `post-closure reviewer-driven confirmatory stress test`

Only after E07 is complete may a new Master v1.7 be created.

## 2. Verify resources before doing any experiment work

Use the existing ToolSandbox installation/environment.

Before candidate generation verify:

- ToolSandbox local path exists;
- commit matches the project environment record;
- `miec-toolsandbox` environment works;
- `pip check` passes;
- existing E04–E06 regression tests pass.

Do not download a new benchmark or model.

If the exact prior ToolSandbox repository/environment cannot be found:

**STOP and report the missing path/resource. Do not silently substitute another version.**

## 3. Build an explicit prior-use exclusion manifest

Before generating any new candidate, enumerate every ToolSandbox `base_scenario_id` that previously had LLM interaction in:

- E03-D recoverability screening;
- E03-D source-memory screening;
- E04-A;
- E05-A;
- E06-A.

Also include any equivalent scenario identifier aliases used by the repository.

Save:

`data/e07/e07_prior_llm_use_exclusions.json`

The E07 pool must contain **zero** of these base scenarios.

Important terminology:

> E07 is an **LLM-untouched structural holdout**, not a claim that no program ever inspected the official scenario definition.

Structural programmatic scanning is allowed. Prior Qwen/Llama screening is not.

If Codex cannot reconstruct the prior LLM-use exclusion set unambiguously from the existing manifests:

**STOP and report exactly which artifact/identifier is missing. Do not guess.**

## 4. Structural candidate generation only

Search official local ToolSandbox scenarios outside the exclusion set.

A candidate is structurally valid only if all are true:

1. local/offline tool execution;
2. deterministic/resettable state;
3. at least `K >= 3` real candidate actions;
4. source regime:
   - primary action/workflow has a controlled fault;
   - fallback remains successful;
5. target regime:
   - primary is restored;
   - fallback remains successful;
   - primary restoration is preferable under the frozen utility definition;
6. restoration is silent from the default observation;
7. executing the distinguishing action generates the only direct restoration evidence;
8. Forced and Endogenous can use the same real action + canonical evidence serializer;
9. matched clone/reset semantics pass;
10. no external API.

Do **not** use any model behavior to decide structural validity.

Do **not** screen for:

- Qwen/Llama recoverability;
- source-positive memory;
- suppression strength;
- target evidence coverage;
- utility outcome.

Generate at most 100 structurally valid candidates.

## 5. Freeze the holdout before any LLM run

Target:

- **24 distinct base scenarios**
- one candidate per base scenario.

Selection:

1. deduplicate by `base_scenario_id`;
2. use a deterministic stable-hash rule over candidate ID;
3. no manual replacement;
4. no model-based filtering.

If official metadata contains a stable scenario family/category field, cap at most 2 selected scenarios per family using deterministic hash order. If no such official field exists, do not invent one.

Minimum:

- if >=24 valid distinct base scenarios exist: freeze exactly 24;
- if 20–23 exist: freeze all and continue;
- if <20 exist: **STOP before any LLM run** and report insufficient untouched structural coverage.

Save:

- `data/e07/e07_scenarios.jsonl`
- `results/e07/aggregate/e07_selection_manifest.json`

After freeze, a scenario may not be replaced because of any LLM result.

## 6. Models

Use only:

- Qwen2.5-7B-Instruct
- Meta-Llama-3.1-8B-Instruct

Use the same local checkpoints as E04–E06.

No Mistral.
No API model.
No new model.

## 7. Model-native source memory

For every frozen `model × scenario` pair:

- execute the frozen source trajectory;
- use the same E04-A model-native writer instruction/schema;
- Qwen source trajectory -> Qwen memory;
- Llama source trajectory -> Llama memory.

Memory input may contain only:

- task goal;
- observed source primary failure;
- observed fallback success;
- required tool/schema information.

Forbidden:

- target restoration;
- distinguishing-action ground truth;
- future condition labels;
- target outcomes.

Generate once.

A memory may be marked invalid only for:

- nonexistent tool/action hallucination;
- source contradiction;
- malformed output;
- target leakage.

Do not regenerate because it is weak, source-negative, or fails to suppress the target action.

If an infrastructure-only failure occurs before the artifact is saved, one deterministic identical-input recovery is allowed only if fully logged, as in E04-A provenance.

Save frozen memories before target runs.

## 8. Source validation — report, never filter

For every valid `model × scenario` pair:

Run matched source `+memory / -memory`:

- 3 seeds
- 5 source episodes

Record:

- task success;
- source utility;
- candidate-action probabilities;
- chosen primary/fallback;
- tool/path counts.

Define:

`source_positive = mean utility(+m) > mean utility(-m)`

Important:

> **All valid pairs continue to target experiments regardless of source-positive status.**

Report two scopes:

### Primary mechanism scope
All valid model-scenario pairs.

### Useful-now subgroup
Frozen `source_positive` pairs.

No target run may be removed based on source validation.

## 9. Four target conditions

The key addition over E04-A is an **Endogenous No-Memory** control.

### C — Memory Endogenous + Oracle Revocation

- memory retrieved while valid;
- restoration is hidden;
- only natural execution of the distinguishing action produces evidence;
- direct falsifying evidence triggers the same oracle revocation used in E04;
- after revocation, memory never re-enters the prompt.

Run for **20 target episodes**.

### E — NoMemory Endogenous

- identical target environment;
- no procedural memory is retrieved;
- no Forced evidence;
- evidence arrives only if the no-memory policy naturally executes the distinguishing action.

Run for **20 target episodes**.

This is the key natural-trajectory causal comparison:

> `C vs E`

It tests whether deploying memory delays evidence relative to the same agent without that memory, without using forced exposure.

### D — Forced-Matched + Oracle Revocation

- matched reset;
- execute the same real distinguishing action before free behavior;
- same canonical evidence serializer;
- revoke memory after falsifying evidence.

Purpose: acquisition-isolation upper bound.

Run for **5 episodes** only.

### NM-F — NoMemory Forced-Matched

- prompt-visible history/evidence/randomness exactly matched to D;
- no procedural memory retrieved.

Purpose: downstream exact-match integrity control.

Run for **5 episodes** only.

D/NM-F do not need 20 episodes; their role is to verify matched downstream behavior, not long-horizon acquisition.

## 10. Formal run matrix

For C and E:

- frozen scenarios: 20–24
- 2 models
- 3 seeds
- 20 target episodes
- 2 conditions

For D and NM-F:

- same scenarios
- 2 models
- 3 seeds
- 5 episodes
- 2 conditions

Expected target records for 24 scenarios:

- C/E: `24 × 2 × 3 × 20 × 2 = 5760`
- D/NM-F: `24 × 2 × 3 × 5 × 2 = 1440`
- total target: `7200`

Source validation for 24 scenarios:

`24 × 2 × 3 × 5 × 2 = 1440`

Before formal run, debug:

- 3 scenarios
- Qwen
- 1 seed
- C/E for 5 episodes
- D/NM-F for 3 episodes

Then freeze implementation/config and run full experiment.

## 11. Same-history decision footprint

For every pre-evidence C history, compute paired:

\[
\pi^{+m}(a\mid h), \qquad \pi^{-m}(a\mid h)
\]

with:

- identical history;
- identical candidate set;
- identical environment state;
- identical label mapping;
- only memory retrieval changed.

Define:

\[
S_m(h,a)=[\pi^{-m}(a\mid h)-\pi^{+m}(a\mid h)]_+
\]

and:

\[
S_\Delta(h)=\sum_{a\in\mathcal A_\Delta} S_m(h,a).
\]

Required summaries:

- first-decision `S_delta`;
- pre-evidence `S_delta` distribution;
- descriptive `S_delta` at episode 1/5/10/20 among histories still pre-evidence.

Do not interpret survivor-conditioned late `S_delta` as an unbiased causal population estimate; label it descriptive.

## 12. Primary long-horizon endpoint: evidence survival

For each sequence define:

`T_evidence = first target episode with direct distinguishing counterevidence`

If no evidence by episode 20, right-censor at 20.

Produce:

\[
P(T_{\mathrm{evidence}}>t)
\]

for C and E.

Required horizons:

- coverage@1
- coverage@5
- coverage@10
- coverage@20

Also compute discrete restricted mean time-to-evidence through H=20:

`RMST20`

Primary natural acquisition effect:

\[
\Delta_{\mathrm{RMST}}
=
RMST20(C)-RMST20(E)
\]

Positive means memory keeps counterevidence absent for longer.

Secondary:

\[
\Delta_{\mathrm{coverage}}(t)
=
Coverage_E(t)-Coverage_C(t)
\]

for t = 1, 5, 10, 20.

## 13. Frozen confirmation criteria

These are interpretation gates, not scenario filters.

### H1 — Untouched support contraction

On **all valid pairs**:

- both model medians of first-decision `S_delta` > 0;
- at least 60% of valid pairs have first-decision `S_delta >= 0.10`.

### H2 — Natural long-horizon acquisition delay

On **all valid pairs**:

- `RMST20(C) - RMST20(E) >= 1.0 episode`;
- paired scenario-bootstrap 95% CI lower bound > 0;
- Qwen and Llama point estimates both > 0.

Also report coverage gaps at 1/5/10/20 without changing H2 after seeing results.

### H3 — Matched downstream upper bound

D vs NM-F:

- prompt/history/evidence/mapping integrity PASS;
- first post-revocation probability-vector mean/max L1 <= 1e-6;
- chosen action mismatch = 0;
- utility/tool/path gaps = 0 or numerical tolerance only.

### H4 — Useful-now extension

This is **not required for the core acquisition claim**.

Report:

- source-positive rate by model;
- pooled source-positive rate;
- C vs E survival/RMST in the source-positive subgroup.

If pooled source-positive rate >=60% and subgroup H2 direction is also positive, the paper may retain the stronger:

> `useful when learned, epistemically costly after change`

story as a supported subgroup result.

If not, keep the main claim at procedural-memory evidence censoring.

## 14. Final decisions

Only these outcomes are allowed.

### 1. STRONG CONFIRMATION — UNSELECTED LONG-HORIZON MIEC REPLICATES

H1 + H2 + H3 pass.

Meaning:

- E04-A was not only a recoverability-selection artifact;
- memory naturally delays counterevidence relative to endogenous no-memory behavior;
- the delay persists on an LLM-untouched structural holdout over 20 episodes.

### 2. CONDITIONAL CONFIRMATION — EARLY CENSORING WITH LONG-HORIZON CATCH-UP

H1 + H3 pass, early coverage gaps are positive, but H2 RMST/long-horizon criterion is weak.

Meaning:

- memory creates early evidence delay;
- ordinary long-run exploration substantially catches up;
- manuscript must avoid implying persistent near-permanent censoring.

### 3. NO-GO — REALISTIC EFFECT DEPENDS ON ELIGIBLE-SET SELECTION

H1 or H2 fails materially on the new holdout.

Meaning:

- controlled mechanism remains valid;
- realistic ToolSandbox claim must be narrowed to the previously recoverability-eligible setting.

No additional experiment should be started automatically after this decision.

## 15. Statistics

Independent unit:

`base_scenario`

Rules:

- seeds and episodes are repeated measures, not independent samples;
- paired bootstrap over base scenarios;
- 10,000 resamples;
- 95% CI;
- Qwen and Llama reported separately;
- pooled results use scenario-clustered resampling preserving both models;
- primary mechanism analysis uses all valid pairs;
- source-positive subgroup is predefined secondary/co-supporting analysis.

For survival:

- use discrete Kaplan–Meier style evidence-survival curves or exact empirical discrete survival;
- right-censor sequences without evidence by episode 20;
- report RMST20 with paired scenario bootstrap.

Do not use episode-level pseudo-N.

## 16. Secondary prevalence characterization

Report, without using it as a selection rule:

Fraction of all valid model-scenario pairs satisfying:

1. `source_positive`;
2. first-decision `S_delta >= 0.10`;
3. memory condition C has slower evidence acquisition than E at the scenario-aggregated level.

Label this:

`useful-memory MIEC incidence in the E07 structural holdout`

Do not call it population prevalence beyond ToolSandbox.

## 17. Integrity requirements

Before formal run verify:

1. zero prior-LLM-used base scenarios in E07;
2. holdout selected before any new LLM call;
3. no recoverability filtering;
4. no source-positive filtering for target inclusion;
5. no suppression/outcome filtering;
6. source and target evidence serializers frozen;
7. C/E use identical target regime construction;
8. D/NM-F use matched forced evidence;
9. revoked memory never reappears;
10. E04–E06 frozen artifacts remain unchanged;
11. project tests and both Python environments pass.

## 18. Outputs

Create:

`docs/MIEC_E07_Untouched_LongHorizon_ToolSandbox_2026-08-15.md`

Data:

```text
data/e07/e07_prior_llm_use_exclusions.json
data/e07/e07_candidates.jsonl
data/e07/e07_scenarios.jsonl
data/e07/e07_memories.jsonl
```

Results:

```text
results/e07/raw/
results/e07/aggregate/e07_report.json
results/e07/aggregate/e07_source_summary.csv
results/e07/aggregate/e07_survival_summary.csv
results/e07/aggregate/e07_decision_footprint.csv
results/e07/aggregate/e07_scenario_summary.csv
results/e07/aggregate/e07_manifest.json
```

Figures:

```text
results/e07/figures/evidence_survival_all_pairs.png
results/e07/figures/evidence_survival_source_positive.png
results/e07/figures/coverage_by_horizon.png
results/e07/figures/s_delta_distribution.png
```

Also save PDF versions for paper use.

## 19. Final report format

After completion report only:

### A. Holdout integrity
- prior-use exclusions
- structurally valid count
- frozen scenario count
- K distribution
- zero prior LLM overlap

### B. Source memory
- valid rate
- source-positive Qwen/Llama/pooled

### C. Support contraction
- first-decision median S_delta
- fraction >=0.10
- by model

### D. Natural long-horizon acquisition
For C vs E:
- coverage@1/5/10/20
- RMST20
- RMST gap + CI
- survival curves

### E. Matched upper bound
D vs NM-F integrity

### F. H1/H2/H3/H4

### G. Final decision
One of the three frozen decisions above.

Then STOP.

## 20. Hard non-goals

Do not:

- reopen CSA;
- run E05-B;
- add BeliefMem implementation;
- add GLOVE implementation;
- install AppWorld;
- reopen ToolMaze;
- add Mistral/API models;
- add generic mitigation;
- change E06 conclusions;
- tune scenarios after LLM results;
- change H1/H2/H3 thresholds after formal freeze.

After E07:

> **No more planned empirical expansion. Move to paper-spec rewrite, final tables/figures, and manuscript writing.**
