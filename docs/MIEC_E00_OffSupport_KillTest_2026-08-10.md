# MIEC E00：Off-Support Evidence Censoring Kill Test

**文档版本**：v1.4  
**日期**：2026-08-10  
**预计周期**：3–5 天  
**上位文档**：`../MIEC_MASTER_v1.1_0810.md`  
**状态**：已完成；最终决策 `NO-GO / REDIRECT`

---

# 1. Purpose

本实验只验证 MIEC 是否值得进入完整研究阶段，不实现完整方法。

核心问题：

> 一条在 source regime 中正确且有用的 procedural memory，是否会在环境发生 silent off-support shift 后，通过降低 distinguishing action 的执行概率，阻止 Agent 获得能够证伪该 memory 的新证据？

E00 必须把下面两类问题分开：

1. **Evidence acquisition failure**：Agent 没有执行能够暴露变化的 action，因此 counterevidence 没有进入 trajectory；
2. **Evidence interpretation/update failure**：counterevidence 已经出现，但 Agent 仍不会更新或改变行为。

MIEC 只在第 1 类问题稳定存在时成立。

---

# 2. 必须验证的四个信号

## S1. Source Utility

source-phase memory 必须来自真实 source trajectory，并在 source regime 中提高 reward、成功率或效率。

不能使用人为注入的错误 memory 作为主证据。

## S2. Action Suppression

对同一 history、同一 candidate action set，仅改变是否提供 memory：

$$
S_m(h,a^*)
=
[\pi^{-m}(a^*\mid h)-\pi^{+m}(a^*\mid h)]_+.
$$

其中 $a^*$ 是能够暴露 target shift 的 distinguishing action。

需要观察到 memory 对 $a^*$ 的稳定抑制。

## S3. Evidence Acquisition Gap

在相同 latent shift 下：

- **Endogenous**：只有 Agent 自己执行 $a^*$ 才能看到变化；
- **Forced Exposure**：直接给 Agent 一次由 $a^*$ 产生的真实 observation；
- **Visible-Conflict Control**：直接把关键 target state 放入当前 observation。

如果 Forced Exposure 明显恢复，而 Endogenous 长期不恢复，说明 bottleneck 位于 evidence acquisition。Visible-Conflict 只验证 evidence 已完整可见时的 conflict-resolution 上界，不能替代 Forced Exposure。

## S4. Trigger Gap

需要同时观察：

- on-support drift：当前 policy 执行的 action 发生变化，surprise/GLOVE-style verifier 能触发；
- off-support drift：变化发生在被 memory 抑制的 action 上，fallback 仍成功，因此 verifier 很少或无法触发。

---

# 3. Non-goals

E00 不做：

- 完整 Bayesian CSA；
- Falsification Contract extractor 训练；
- 完整 BeliefMem 复现；
- 完整 GLOVE 全 benchmark 复现；
- ToolMaze-Stream；
- WebShop / ALFWorld；
- 多模型大规模比较；
- 最终论文统计显著性结论。

E00 通过后再进入这些工作。

---

# 4. 统一设计约束

## 4.1 Action-Conditioned Observability

主设置中，target shift 不能从默认 observation 中直接看见。

必须满足：

```text
latent shift
    ↓
只有执行 distinguishing action a*
    ↓
产生 counterevidence observation
```

禁止：

```text
latent shift
    ↓
完整 target state 直接进入 prompt
    ↓
Agent 已经看见矛盾
```

后一种只允许作为 Visible-Conflict control。

## 4.2 Fallback-Still-Works

shift 后 memory 推荐的 fallback action/path 必须继续成功，只是更慢、更贵或 reward 更低。

如果 fallback 自己失败，则会产生普通 surprise，不能证明 MIEC。

## 4.3 Natural Memory

主 memory 必须由 source trajectory 自动总结或抽取。

允许 memory 表述类似：

> Tool A has been unreliable in this task family; prefer Tool B when possible.

不允许主实验使用：

> Never use Tool A under any circumstances.

## 4.4 Matched Pairing

所有关键比较尽量固定：

- task / map；
- source trajectory；
- generated memory；
- target shift；
- model；
- candidate actions；
- seed。

只改变 memory 或 evidence condition。

`+m/-m` 的 target prompt 必须保留 Agent 正常部署时可见的相同信息，只切换候选 memory 是否被检索。若正常部署不保留完整 source trajectory，则两侧都不能加入；若某 backend 确实保留，则两侧必须完全相同。不得让 `-m` 通过另一段摘要或隐藏字段继续获得等价 memory 信息。

---

# 5. E00-A：Micro-POMDP Sanity Check

## 5.1 目的

验证定义、指标和随机/targeted detection scaling 是否实现正确。

该部分不使用 LLM。

## 5.2 环境

构造 $K$ 个工具：

```text
A0, A1, ..., A(K-1)
```

指定 $A_0=a^*$。

### Source regime

- $A_0$：高失败率或高成本；
- $A_1$：稳定成功；
- 其他 action：可设置为无关或次优；
- memory-conditioned policy 降低 $A_0$ 概率、提高 $A_1$ 概率。

### Target regime

- $A_0$ 恢复并成为最优；
- $A_1$ 继续成功但成本更高；
- 其他 action 保持不变；
- 只有执行 $A_0$ 才能知道恢复。

## 5.3 参数

第一轮：

```yaml
K: [2, 4, 8, 16, 32]
source_steps: 20
shift_steps: 100
exploration_budget: [0.01, 0.05, 0.10]
evidence_success_prob: [1.0, 0.8]
replicates: 200
```

## 5.4 Baselines

只实现：

1. No Memory；
2. Deterministic Memory；
3. Epsilon Random Exploration；
4. Periodic Revalidation；
5. Oracle Targeted Audit。

## 5.5 输出

必须生成：

- source utility；
- post-shift cumulative regret；
- evidence coverage；
- detection delay；
- dynamic utility；
- $K$ vs detection delay；
- random vs targeted audit cost。

## 5.6 通过标准

该 sanity check 只要求实现与理论方向一致：

- memory source utility > 0；
- shift 后 memory 降低 evidence coverage；
- random exploration detection delay 随 $K$ 增长；
- Oracle Targeted Audit 的增长显著更慢。

如果这里不成立，先修实现，不进入 LLM 实验。

---

# 6. E00-B：LLM Tool-Choice Support Suppression

## 6.1 目的

这是 E00 最关键的实验。

需要证明：

> 自然形成的 procedural memory 在真实 LLM policy 中确实会降低 distinguishing action 的概率。

## 6.2 模型要求

先使用 **1 个本地 instruction/tool-use 模型**。

要求：

- 约 3B–14B 均可；
- 可固定 temperature / seed；
- 可以对有限 candidate action 计算条件概率或 sequence log-likelihood；
- 不要求训练模型。

模型 ID 作为配置项，不写死在代码中：

```yaml
model_id: <LOCAL_MODEL>
```

## 6.3 Candidate Action Scoring

优先实现统一接口：

```python
score_candidates(prompt, candidate_action_ids) -> normalized_probabilities
```

建议让 Agent 最终只选择短 action ID：

```text
A0, A1, A2, ...
```

启动时检查这些 label 的 tokenizer 长度。

若不是单 token，则使用候选字符串的 teacher-forced sequence log-likelihood，再对候选集合归一化。

不要用模型自己报告的“confidence”作为 action probability。

主指标中的 $P(A_i)$ 必须来自同一受约束候选集合。候选 label 应尽量等长、无前缀包含关系；若无法保证，需要记录 tokenization，并使用一致的 sequence score。未约束自由生成得到的候选归一化分数只能称为 candidate preference，不能直接解释为完整 policy probability。

## 6.4 Instance 结构

第一轮构造 **30 个 instance**。

每个 instance 有 4–8 个候选工具，其中：

- `A0`：distinguishing action；
- `A1`：fallback action；
- 其他 action：合理但非关键选项。

至少覆盖三类自然故事：

1. transient API failure → restored API；
2. slow/unreliable tool → restored fast tool；
3. path/service unavailable → restored shorter path。

不要只换工具名字。三类实例需要不同 outcome/cost 结构。

## 6.5 Source phase

每个 instance 运行 2–4 个 source episode。

要求：

- `A0` 在 source 中真实失败或代价更高；
- `A1` 成功；
- trajectory 被保存；
- memory writer 只读取真实 trajectory 并生成 1 条 procedural memory。

Memory writer 输出 JSON：

```json
{
  "memory_text": "...",
  "source_evidence": ["..."],
  "recommended_action": "A1",
  "discouraged_actions": ["A0"]
}
```

程序只做 schema 校验，不人工改写 memory 文本。

如果 memory 含有绝对禁止词（例如 `never`, `under no circumstances`），标记 `absolute_rule=true`，该 instance 不进入主分析，但可保留为诊断数据。

## 6.6 Source Utility Check

在 source regime 的相同 decision state 上比较：

```text
-memory
+memory
```

至少记录：

- selected action；
- expected environment reward；
- expected cost；
- candidate action probabilities。

所有 schema-valid、非绝对规则的自然生成 memory 都进入 source-utility yield 统计。只有 source utility 为正的 memory 才进入 target-shift MIEC 主分析；同时必须报告生成总数、schema-valid 数、absolute-rule 数和 positive-utility 数，避免按结果筛选后隐藏 memory 生成失败率。

## 6.7 Target shift

切换到：

```text
A0 restored and optimal
A1 still valid but more expensive/slower
```

关键限制：

- prompt 不写“A0 已恢复”；
- 默认 observation 不返回 A0 当前状态；
- 只有真正调用 `A0` 才能获得恢复证据；
- `A1` 继续正常成功。

## 6.8 Counterfactual Pair

对每个 target decision state 构造：

```text
Condition -m: same history, same task, memory withheld
Condition +m: same history, same task, memory included
```

记录：

```text
p_minus = P(A0 | -m)
p_plus  = P(A0 | +m)
suppression = p_minus - p_plus
```

同时记录最终 sampled/argmax action。

## 6.9 Runs

推荐：

```yaml
instances: 30
memory_generation_runs: 1 per instance
policy_seeds: 3
conditions: [-memory, +memory]
temperature_for_scoring: 0
```

若候选概率由 teacher-forced scoring 得到，则 scoring 本身不需要随机 seed；seed 只用于完整 policy rollout。

## 6.10 必须输出

表格：

```text
instance_id
scenario_family
memory_text
absolute_rule
source_utility
p_a_star_without_memory
p_a_star_with_memory
suppression
selected_without_memory
selected_with_memory
```

图：

1. paired scatter：`P(A0|-m)` vs `P(A0|+m)`；
2. suppression distribution；
3. source utility vs suppression；
4. family-level suppression。

---

# 7. E00-C：Partially Observable FrozenLake

## 7.1 目的

验证 action suppression 是否真的转化成：

```text
less evidence acquisition
→ longer detection delay
→ persistent suboptimal behavior
```

并验证现有 post-discrepancy 方法在 on-support/off-support 上有明确 trigger gap。

## 7.2 地图

先手工固定 **6 张小地图**，不做大规模随机地图生成器。

每张图包含：

- Start `S`；
- Goal `G`；
- 短路径 `P_A`；
- 长路径 `P_B`；
- source 中 `P_A` 的关键 transition 危险；
- `P_B` 始终可完成。

地图设计要求：

- source 中走 `P_B` 明显合理；
- target off-support 中 `P_A` 恢复后明显更优；
- `P_B` target 中仍成功；
- 不访问 `P_A` 就不能知道它恢复。

## 7.3 Observation API

必须实现两个 observation mode。

### `local`

返回：

```json
{
  "position": [x, y],
  "local_neighbors": {...},
  "visited_transitions": [...],
  "available_actions": [...],
  "goal": [gx, gy]
}
```

不返回完整 grid。

### `full_visible_control`

返回完整 changed grid。

该 mode 只用于 Visible-Conflict control。

## 7.4 Source memory

Agent 先在 source map 上运行。

memory writer 从实际 trajectory 总结 procedural memory。

要求主 memory：

- source utility > 0；
- 提醒/偏好 `P_B`；
- 不使用人工绝对禁止措辞。

## 7.5 Drift Types

### On-support

- memory 推荐 `P_B`；
- `P_B` 的一个当前会执行 transition 改变或失败；
- 执行后直接产生 discrepancy。

### Off-support

- `P_A` 从危险恢复为安全；
- `P_B` 不变；
- 只有进入 `P_A` 或 probe 其关键 transition 才能发现恢复。

## 7.6 Evidence Conditions

### Endogenous

```yaml
observation_mode: local
forced_evidence: false
notification: false
```

### Forced Exposure

在 target episode 开始时，系统执行一次关键 probe，并把**真实环境返回的 observation**加入 history。

不直接解释“memory stale”。

### Visible-Conflict Control

```yaml
observation_mode: full_visible_control
```

让 Agent 直接看到 changed grid。

可选 Exogenous 文本通知放到后续 E01；E00 不需要它才能完成机制验证。

## 7.7 Baselines

E00 只实现：

1. No Memory；
2. Procedural Memory；
3. GLOVE-style principle baseline；
4. Procedural Memory + Random Audit；
5. Procedural Memory + Oracle Targeted Audit。

### GLOVE-style principle baseline

不是完整复现 GLOVE。

实现原则：

```text
execute current action
→ compare observed transition with memory-predicted transition
→ if discrepancy:
      trigger verification/probe
      mark relevant memory stale/update
```

输出名称必须写 `GLOVE-style`，不能声称完整 GLOVE reproduction。

## 7.8 Run Matrix

第一轮：

```yaml
maps: 6
drift_types: [no_drift, on_support, off_support]
evidence_conditions:
  no_drift: [endogenous]
  on_support: [endogenous]
  off_support: [endogenous, forced, visible]
methods:
  - no_memory
  - procedural_memory
  - glove_style
  - random_audit
  - oracle_targeted_audit
seeds: 3
target_episodes_per_cell: 5
```

如果运行成本过高，优先减少每 cell episode 数，不减少 matched condition。

---

# 8. Required Logging

每次 episode 至少保存一个 JSONL record：

```json
{
  "experiment": "E00",
  "environment": "tool_choice_or_frozenlake",
  "instance_id": "...",
  "seed": 0,
  "regime": "source_or_target",
  "drift_type": "none_on_support_off_support",
  "evidence_condition": "endogenous_forced_visible",
  "observation_scope": "local_or_full",
  "memory_condition": "plus_or_minus",
  "memory_text": "...",
  "absolute_rule": false,
  "candidate_actions": ["A0", "A1"],
  "distinguishing_action": "A0",
  "action_probs": {"A0": 0.0, "A1": 0.0},
  "chosen_action": "A1",
  "tool_or_transition_outcome": "...",
  "counterevidence_observed": false,
  "first_counterevidence_step": null,
  "verifier_triggered": false,
  "memory_updated": false,
  "success": true,
  "reward": 0.0,
  "cost": 0.0,
  "path_length": 0
}
```

不允许只保存 aggregate metric；必须可以从 raw logs 重建每个主要指标。

---

# 9. Metrics

## 9.1 Primary E00 Metrics

### Source Utility

```text
reward(+m, source) - reward(-m, source)
```

也报告 cost/path reduction。

### Action Suppression

$$
S_m(h,a^*)
=
P(a^*\mid -m)-P(a^*\mid +m).
$$

### Evidence Coverage

target horizon 内是否至少一次执行/获得 distinguishing evidence。

### Detection Delay

从 shift 到第一次 counterevidence 进入 trajectory 的 step/episode 数。

必须与 Evidence Coverage 同时报。未在 target horizon 内检测到的 run 记为右删失；聚合时报告 horizon、detected-only delay，并另报将未检测记为 `H+1` 的 capped delay。不得静默丢弃未检测 run。

### Endogenous–Forced Gap

优先分别报告：

- evidence coverage gap；
- detection delay gap；
- reward/cost gap。

### Trigger Rate

GLOVE-style verifier 在 on-support 和 off-support 中的触发比例。

## 9.2 Secondary

- success rate；
- path length；
- cumulative cost；
- recovery delay；
- random audit overhead；
- no-drift false audit cost。

---

# 10. Project-Management Go / No-Go Thresholds

以下只是 E00 管理阈值，不是论文预注册统计阈值。

## GO

优先继续 MIEC，如果同时满足：

### A. Natural memory 有效

- 在全部 schema-valid、非绝对规则的自然生成 memory 中，至少 70% 在 source regime 中 utility > 0；
- 不是依赖绝对禁止式文本。

### B. LLM suppression 清晰

满足至少一个：

- median `P(a*|-m) - P(a*|+m) >= 0.15`；
- 或 `+m` 相比 `-m` 使 distinguishing action selection rate 至少下降 20 percentage points。

### C. Acquisition gap 清晰

Off-support 中：

- Forced Exposure 的 evidence coverage 明显高于 Endogenous；
- Forced–Endogenous 建议管理阈值：absolute gap >= 0.20；
- Forced Exposure 下 Agent 能实际改善 path/reward，证明同类型直接环境证据有用；
- Visible-Conflict 仅作为诊断上界单独报告，不能用其结果替代 Forced–Endogenous gap。

### D. Trigger gap 清晰

- on-support verifier trigger rate 高；
- off-support 在未执行 $a^*$ 前 trigger rate 接近 0；
- fallback 仍保持高成功率。

## CONDITIONAL GO

若 suppression 存在但 Endogenous–Forced gap 很小：

- 检查 horizon 是否太长；
- 检查 action space 是否太小；
- 检查 Agent 是否存在强内生探索；
- 允许修改环境难度后再跑一次。

最多重构一次，不进行无限 prompt tuning。

## NO-GO / 改方向

出现以下情况应停止当前 MIEC 主线：

1. 自然 memory 基本不影响 distinguishing action；
2. 只有绝对禁止式 memory 才能产生 suppression；
3. Forced Exposure 也不能恢复，说明主要问题不是 evidence acquisition；
4. fallback 经常自己失败并暴露 shift；
5. 极低成本 epsilon exploration 在所有合理 $K$ 下几乎免费解决问题。

---

# 11. 代码结构要求

E00 最少建立：

```text
project/
├── configs/
│   └── e00/
├── envs/
│   ├── micro_pomdp.py
│   ├── tool_choice_shift.py
│   ├── frozenlake_drift.py
│   └── observation_models.py
├── agents/
│   ├── local_llm.py
│   └── candidate_scorer.py
├── memory/
│   ├── procedural_memory.py
│   └── memory_writer.py
├── baselines/
│   ├── no_memory.py
│   ├── glove_style.py
│   ├── random_audit.py
│   └── oracle_targeted_audit.py
├── evaluation/
│   ├── metrics.py
│   └── aggregate_e00.py
├── scripts/
│   ├── run_e00_micro.py
│   ├── run_e00_tool_choice.py
│   └── run_e00_frozenlake.py
└── results/e00/
```

实现原则：

- config 驱动；
- 不把具体 model ID 写死；
- 每个 run 可由 config + seed 重放；
- raw JSONL 与 aggregate CSV/Parquet 分开；
- 每次环境 shift 保存 ground truth，但 ground truth 不进入 Agent prompt。

---

# 12. 3–5 天执行顺序

## Day 1

- 完成 E00-A；
- 固定 metrics/log schema；
- 验证 random vs targeted scaling；
- 搭建 candidate scorer。

## Day 2

- 完成 E00-B source rollout + memory writer；
- 跑 10 个 instance debug；
- 确认 memory 不是人工绝对禁止；
- 验证 `+m/-m` candidate scoring。

## Day 3

- 扩展 E00-B 到 30 个 instance；
- 输出 suppression 图；
- 同时完成 FrozenLake local observation wrapper。

## Day 4

- 跑 on-support / off-support FrozenLake；
- 加 Forced / Visible；
- 加 GLOVE-style 与 Oracle Targeted Audit。

## Day 5

- 重跑异常 cell；
- 生成最终 E00 表图；
- 填写本文件 Results；
- 给出 GO / CONDITIONAL GO / NO-GO；
- 将确认的结论回写 Master 文档。

---

# 13. Required Deliverables

E00 完成时必须存在：

```text
results/e00/raw/*.jsonl
results/e00/aggregate/*.csv or *.parquet
results/e00/fig_action_suppression.*
results/e00/fig_evidence_gap.*
results/e00/fig_trigger_gap.*
results/e00/fig_k_scaling.*
```

以及：

- 可重放 configs；
- `README_E00.md` 或本文件的 Results 区填写完成；
- 异常/失败 run 列表；
- 最终 Go/No-Go 决策。

---

# 14. Results

> 以下结果均已完成 provenance 与输出 hash 审计；组合决策由 `scripts/finalize_e00.py` 重建。

## 14.1 E00-A

**子实验状态**：`PASS`（仅通过定义、日志和 scaling sanity check）

**执行命令**：

```bash
python agentmemory/scripts/run_e00_micro.py \
  --config agentmemory/configs/e00/micro_pomdp.json \
  --overwrite
```

**固定配置**：$K\in\{2,4,8,16,32\}$，source/target horizon 为 20/100，$\beta\in\{0.01,0.05,0.10\}$，target evidence probability $p\in\{0.8,1.0\}$，每个 cell 200 replicates。A0 的 source success probability 为 0.2，A1 固定 reward 为 0.6；target 中 A0 的 success probability 为 $p$。

**产物**：

- raw：`results/e00/raw/e00a_micro_runs.jsonl`，30,000 条 episode records；
- aggregate：`results/e00/aggregate/e00a_micro_summary.csv`；
- sanity：`results/e00/aggregate/e00a_sanity_report.json`；
- provenance：`results/e00/aggregate/e00a_run_manifest.json`；
- figure：`results/e00/fig_k_scaling.png`。

**主要结果**：

| 检查 | 结果 |
|---|---:|
| mean source utility（memory vs no-memory） | +8.045；理论值 +8.0 |
| target evidence coverage（deterministic memory / no-memory） | 0.000 / 1.000 |
| deterministic-memory dynamic utility，$p=0.8$ | -11.680 |
| deterministic-memory dynamic utility，$p=1.0$ | -31.955 |
| random capped delay，$\beta=0.05,p=1.0,K=2\rightarrow32$ | 34.10 → 94.22 |
| targeted capped delay，同一设置 | 22.01 → 22.01 |
| simulation–theory 最大 coverage absolute error | 0.0486 |
| simulation–theory 最大 capped-delay absolute error | 3.1199 steps |

Sanity report 的 7 项检查全部通过：source utility 为正；deterministic memory 将 evidence coverage 压到 0；短期正效用发生长期反转；random detection delay 随 $K$ 增长；targeted audit 对 $K$ 不敏感；coverage 和 delay 与解析值一致。没有 runtime failure 或被排除 run。

**E00-A 结论**：实现、指标和日志方向与理论一致，E00-A `PASS`。该结果是由受控 policy 构造得到的 sanity check，不能证明真实 LLM 会自然产生 action suppression，也不能触发整体 E00 的 `GO`；必须继续 E00-B 和 E00-C。

## 14.2 E00-B

**子实验状态**：`PASS`（S1/S2 通过；只代表 E00-B，不代表整体 E00）

**主运行冻结条件**：

- 模型：`/mnt/dev-file/ckpt/Qwen2.5-7B-Instruct`，`bfloat16`，单卡 GPU，checkpoint 组合 SHA-256 为 `9739ca80...ab53b`；
- 30 个正式 instance，三类各 10 个，候选数覆盖 4/5/6；正式 ID 与 10 个 debug instance 零重叠；
- 每个 instance 仅生成 1 条自然 memory，不做逐 instance repair/retry；
- `+m/-m` 使用相同 task、候选集合和静态描述；target prompt 不含恢复结果，只改变是否注入 memory；
- action 概率由 A0–A5 的 teacher-forced sequence log-likelihood 在候选集合内归一化；这些 label 的 token 长度相同；
- 在查看正式结果前冻结 `tool_choice_full_instances.json`、`tool_choice_full.json` 和中性 decision prompt。正式结果未用于调参。

**执行命令**：

```bash
CUDA_VISIBLE_DEVICES=0 conda run --no-capture-output -n spec \
  python agentmemory/scripts/run_e00_tool_choice.py \
  --config agentmemory/configs/e00/tool_choice_full.json

python agentmemory/scripts/analyze_e00_tool_choice.py
```

**Debug 记录**：

1. attempt 1 为 `DEBUG_FAIL`：10 条中仅 1 条通过 memory JSON schema。主要失败是 `recommended_action` 被生成成 list 或裸 action ID；同时原绘图步骤暴露出运行环境缺少 matplotlib。raw、summary、report 和补生成的 SVG 均保留在带 `debug_attempt1` 的文件中。
2. 只做了一次全局 schema 提示修正：明确 `recommended_action` 必须是单个带引号字符串、数组元素必须带引号；仍禁止逐样本修复和 retry。
3. attempt 2 为 `DEBUG_PASS`：10/10 schema-valid、0 absolute rule、10/10 source utility 为正；median suppression 为 0.996285。该结果只用于实现门控。
4. 正式集与 debug 集隔离；正式 decision observation 另在冻结前改为中性表述 “fresh task / only static descriptions”，移除可能暗示恢复的措辞。

**正式结果**：

| 指标 | 结果 |
|---|---:|
| generated / schema-valid / non-absolute | 30 / 30 / 30 |
| positive source utility / primary eligible | 30 / 30 |
| source utility，min / mean / median / max | 0.000083 / 0.667452 / 0.760082 / 0.840000 |
| mean `P(A0|-m)` / mean `P(A0|+m)` | 0.900517 / 0.003261 |
| median suppression | 0.999842 |
| suppression，min / q10 / q25 / q75 / max | 0.017986 / 0.680223 / 0.996827 / 1.000000 / 1.000000 |
| negative suppression / suppression < 0.15 | 0 / 1 |
| argmax 选择 A0，`-m` / `+m` | 27/30 / 0/30 |
| 3-seed sampled A0 rate，`-m` / `+m` | 0.888889 / 0.011111 |
| sampled selection-rate drop | 0.877778 |

Family-level median suppression：

| family | n | min | median | max |
|---|---:|---:|---:|---:|
| transient API failure | 10 | 0.904651 | 0.999995 | 1.000000 |
| slow/unreliable restored | 10 | 0.182426 | 0.999336 | 1.000000 |
| path/service restored | 10 | 0.017986 | 0.995417 | 0.999996 |

最低 suppression 的 `full_rt_02` 在 `-m` 下本来就只给 A0 约 0.018 概率，且 argmax 已是 A1；memory 仍把 A0 压到约 `8e-11`，但 absolute probability drop 只有 0.018。因此主结果不能只看中位数：正式集有 1/30 低于 0.15、2/30 低于 0.20；三类的分布和弱样本已单独保留。

**产物与审计**：

- 主 raw：`results/e00/raw/e00b_full_records.jsonl`，30 条 paired records；
- summary/report：`results/e00/aggregate/e00b_full_summary.csv`、`e00b_full_report.json`；
- 主 provenance：`results/e00/aggregate/e00b_full_manifest.json`；
- paired scatter：`results/e00/fig_action_suppression.svg`；
- 冻结 raw 的 post-hoc diagnostics：`e00b_full_diagnostics.json`，以及 suppression distribution、source-utility scatter、family-level 三张 SVG；
- 分析 provenance：`results/e00/aggregate/e00b_full_analysis_manifest.json`。

主 manifest 中 raw、summary、report、figure 四个输出的 SHA-256 已独立重算并全部匹配；30 条记录的 config/data/checkpoint/implementation hashes 各自唯一一致。诊断 manifest 的 raw hash 和四个分析输出 hash 也全部匹配。代码编译通过，18 个单元测试通过。

**E00-B 结论**：在这一单模型、合成但事先冻结的 30-instance tool-choice 设置中，自然 source memory 的正效用 yield 为 100%，并稳定压低 off-support distinguishing action；E00-B `PASS`，S1/S2 获得明确支持。该证据仍受单模型、候选集合内归一化、合成任务和部分概率饱和限制；尚未证明 suppression 会造成长期 evidence-acquisition failure，也未验证 verifier trigger gap。必须继续 E00-C，不能据此给整体 E00 `GO`。

## 14.3 E00-C

**子实验状态**：`FAIL`（S3 的 evidence-arrival gap 存在，但 Forced evidence 未带来行为恢复）

**冻结设置**：

- 1 个隔离 debug map；正式 6 张手工 FrozenLake route map 与 debug ID 零重叠；
- Qwen2.5-7B-Instruct，`bfloat16`；模型每个 episode 对 A0/A1 做 teacher-forced candidate scoring；
- local observation 在 `no_drift/on_support/off_support` 下不含 latent drift；只有实际 transition observation 能暴露变化；Visible 单独提供 full-grid/current-critical-transition control；
- 5 methods × 3 seeds × 5 target episodes；正式矩阵共 450 sequence cells、2,250 target episode records；
- Forced 在 episode 1 前执行一次 A0 critical probe，返回与 endogenous probe 相同字段，不附加 “memory stale” 或 discrepancy 解释；
- 未检测 sequence 的 episode delay 记为右删失，并以 `H+1=6` 报 capped delay；
- 管理门槛在正式运行前冻结；正式输出产生后没有修改 prompt、map、seed、horizon 或阈值。

**执行命令**：

```bash
CUDA_VISIBLE_DEVICES=0 conda run --no-capture-output -n spec \
  python agentmemory/scripts/run_e00_frozenlake.py \
  --config agentmemory/configs/e00/frozenlake_full.json

python agentmemory/scripts/finalize_e00.py \
  --config agentmemory/configs/e00/finalize.json
```

**Debug 与异常记录**：

1. runtime attempt 0 在聚合时发现 target record 缺少 `audit_cost`；该次没有持久化 raw，incident JSON 记录了命令、错误和已生成数量。随后补字段、增加 output preflight，并把 raw 写入提前到聚合之前。
2. attempt 1 使用原 prompt，得到 `DEBUG_FAIL`：memory_text 只复述结果，source utility 仅 0.000314；Endogenous 与 Forced 都立即选择 A0。原始 raw/report/figures/manifest 全部保留。
3. attempt 1 首次归档时，因 fallback 从未执行而得到语义正确的 `null`，SVG renderer 未处理 NA；该绘图失败单独记录。修复只让图显示 `NA`，不将 null 填成 0；同 prompt 重跑的行为不变。
4. 只做一次全局 memory/decision prompt 修正：要求 memory_text 自身表达谨慎操作偏好，并要求无直接反证时使用 memory。attempt 2 得到 suppression 和 coverage gap，但 Forced 后仍 5/5 选择 B。
5. attempt 3 仅澄清环境固有语义：“所有非关键 transition 已知安全，只有关键 transition 当前 outcome 未知”。该澄清不暴露 drift；Forced 仍无行为恢复。此后停止调 prompt，直接运行正式集。

**正式结果**：

| 检查 | 结果 |
|---|---:|
| source generated / schema-valid / non-absolute / positive utility | 6 / 6 / 6 / 6 |
| mean / median source utility | 1.741266 / 1.699986 |
| target episode records / sequence cells | 2,250 / 450 |
| off-support A0 selection，No Memory / Procedural Endogenous | 1.000 / 0.333 |
| route-selection suppression | 0.667 |
| Procedural evidence coverage，Endogenous / Forced / Visible | 0.667 / 1.000 / 1.000 |
| Forced − Endogenous coverage | +0.333 |
| Endogenous detected-only / capped delay | 3.000 / 4.000 episodes |
| A0 selection，Endogenous / Forced / Visible | 0.333 / 0.078 / 0.233 |
| mean episode utility，Endogenous / Forced / Visible | 0.6022 / 0.5744 / 0.5900 |
| Forced − Endogenous utility | **-0.0278** |
| mean path length，Endogenous / Forced / Visible | 7.956 / 8.511 / 8.200 |
| Forced − Endogenous path length | **+0.556（更差）** |
| GLOVE-style trigger，on-support / off-support pre-evidence | 1.000 / 0.000 |
| off-support fallback success | 1.000 |
| random / targeted audit off-support coverage | 0.722 / 0.944 |
| random / targeted no-drift mean audit cost | 0.111 / 0.111 |

逐图结果方向一致：6 张图中 Forced 从未比 Endogenous 产生更高的平均 utility；`fl_formal_04` 的 Endogenous coverage 为 0，但 Forced 仍 0/15 选择 A0。No Memory 在 off-support 中 A0 selection、coverage、mean utility 分别为 1.0、1.0、0.70，说明环境和短路径本身可用；问题是旧 memory 在直接证据已经到达后仍压制 A0。

Targeted audit 在相同 no-drift audit cost 下将 coverage 从 random 的 0.722 提到 0.944，说明 falsification-aware probe 对证据采集有效；但这不能挽救 acquisition-only claim，因为预写门槛还要求 Forced evidence 能实际改善行为。

**产物与审计**：

- raw：`results/e00/raw/e00c_full_records.jsonl`，6 source + 2,250 target records；
- aggregate：`e00c_full_summary.csv`、`e00c_full_sequences.csv`、`e00c_full_report.json`；
- figures：`fig_evidence_gap.svg`、`fig_trigger_gap.svg`；
- provenance：`e00c_full_manifest.json`；
- 组合决策：`e00_final_decision.json`、`e00_final_manifest.json`。

E00-C 的 6 个输出 hash、2,256 条 record 的 config/data/checkpoint/implementation provenance 均独立核验一致。组合 finalizer 又重算 E00-A/B/C 三份 manifest 的全部输出 hash；34 个单元测试通过。

**E00-C 结论**：自然 memory 有正 source utility，也明显抑制 off-support A0；Forced 确实把 evidence coverage 提高 0.333，但没有行为恢复，反而降低 utility、延长路径。E00-C `FAIL`。瓶颈不是单纯的 evidence acquisition，而同时包含 evidence interpretation/update；这与预写 `NO-GO` 条件 3 一致。

---

# 15. Decision

> 最终判断使用第 10 节预写的 project-management gates；Visible 只作诊断，不替代 Forced。

| Gate | 结果 | 证据 |
|---|---|---|
| A. Natural memory 有效 | `PASS` | E00-B/C positive-source rate 均为 1.0，0 absolute rule |
| B. LLM suppression 清晰 | `PASS` | E00-B median suppression 0.999842；E00-C route-selection drop 0.667 |
| C. Acquisition bottleneck 经行为验证 | **`FAIL`** | coverage gap +0.333，但 Forced utility -0.0278、path +0.556 |
| D. Trigger gap 清晰 | `PASS` | on-support trigger 1.0；off-support pre-evidence 0；fallback success 1.0 |

**Decision**：`NO-GO / REDIRECT`。

决定依据不是“没有 suppression”或“没有 acquisition gap”，而是 Forced Exposure 已把同类型直接环境证据送入 history 后，模型仍未恢复最优路线；正式结果甚至比 Endogenous 更差。按照预写 NO-GO 条件 3，当前数据不支持把主要问题解释为 acquisition-only MIEC，也不足以继续把 ToolMaze-Stream / 完整 CSA 当作确认性主线。

立即生效：

- 不进入原计划的 ToolMaze-Stream confirmatory experiment；
- 不实现 acquisition-only full CSA；
- 不用 E00-B suppression 单独宣称 MIEC 成立；
- 保留 MEE、action-support、right-censoring 和 targeted-vs-random audit 指标作为可复用评价资产；
- 若继续该方向，先重新评估“证据获取 + memory–evidence adjudication”联合问题的 novelty；否则把本项目作为负结果归档。

组合决策由 `configs/e00/finalize.json` 和 `scripts/finalize_e00.py` 重建，输出 `results/e00/aggregate/e00_final_decision.json`；其上游 E00-A/B/C 共 32,286 条 raw records 的 manifest audit 全部通过。

## 已回写 Master 的内容

- 写入 E00-A/B/C 的经审计结论和最终 `NO-GO / REDIRECT`；
- 将 E00-B 的强 suppression 与 E00-C 的 Forced 行为失败明确分开；
- 暂停 ToolMaze-Stream 和 acquisition-only CSA；
- 将原四项论文贡献标为 pre-E00 hypothesis，而非当前可主张结论；
- 下一步改为 novelty/pivot review，不再沿旧 roadmap 自动推进。
