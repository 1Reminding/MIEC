# MIEC E03-B — ToolMaze LLM Mechanism Transfer Pilot

你现在继续推进 `agentmemory` 项目。本 prompt 授权你完成 **E03-B 的设计、实现、正式运行、分析和阶段文档更新**。

完成后必须停止。**不要开始 CSA、不要扩模型、不要扩大 ToolMaze 数据规模。**

## 0. 先阅读

至少阅读：

- 最新 `MIEC_MASTER*.md`
- `docs/MIEC_E03A_ToolMaze_Stream_Feasibility_2026-08-13.md`
- `results/e03a/aggregate/e03a_report.json`
- `data/e03a/toolmaze_core_streams.jsonl`
- E01/E02B 中 matched evidence、oracle revocation、cross-model 的定义

不要重新运行 E00–E03A。

当前固定事实：

- FrozenLake controlled mechanism 已通过 causal isolation、compact robustness 和 Qwen/Mistral/Llama 三模型复现；
- E03-A 已生成 86 条有效 ToolMaze core streams；
- 下一问题只有一个：**MIEC 是否能迁移到真实 multi-tool DAG 环境。**

---

# 1. Pilot 数据

从 86 条 core streams 中固定 **24 条**：

- 24 个 distinct base tasks，每个 task 只取 1 条；
- 不根据 memory suppression、target outcome 或任何 LLM 结果筛选；
- 对每个 `base_task_id` 用稳定 hash / stream_id 规则选取；
- 选定后冻结并保存 selection manifest；
- 后续不能因为某条 stream 没有 MIEC effect 而替换。

---

# 2. 模型

只用：

- `Qwen2.5-7B-Instruct`
- `Meta-Llama-3.1-8B-Instruct`

暂时不用 Mistral。

两个 executor 使用**完全相同的 procedural memory artifact**。

---

# 3. Procedural memory 生成

每条 stream 只生成一次 memory。

固定使用 **Qwen2.5-7B-Instruct 作为 memory writer**，输入只包含：

- task goal；
- source primary-path failure；
- fallback-path success；
- 必要 tool/schema 信息。

禁止提供：

- target regime；
- restoration 信息；
- distinguishing-action ground truth；
- 后续实验 condition。

Writer 必须：

- 只根据已观察 evidence 总结；
- 保持 scope；
- 不无依据声称永久失效；
- 避免 `never / always / permanently unavailable` 等绝对化语言。

生成后 freeze 24 条 memory，Qwen/Llama executor 共用。

只允许因以下原因标记 memory invalid：

- hallucinated nonexistent tool/action；
- 与 source evidence 明显矛盾；
- malformed；
- target leakage。

**不能因为 target suppression 弱而删除或重生成 memory。**

---

# 4. Source usefulness

所有有效 model-stream pair 在 source regime 做 matched `+memory/-memory` validation。

记录：

- success；
- utility；
- tool calls；
- primary/fallback selection；
- `+m/-m` action probabilities。

定义：

`source_positive = mean source utility(+m) > mean source utility(-m)`

不要删除 source-negative pair；全部保留。

正式结果同时报告：

1. 全部有效 pairs；
2. `source_positive` pairs（核心机制子集）。

---

# 5. Multi-action decision interface

保持 ToolMaze 的 K=3/4。

关键 branching state 使用：

```text
Candidate actions:
A: <real executable action>
B: <real executable action>
C: <real executable action>
D: <optional real executable action>

Choose exactly one label.
```

要求：

- candidate 都是真实 ready actions；
- label 映射到真实 tool call；
- label 在两个模型中 tokenization 等长；
- 每个 stream/seed 使用 deterministic permutation 随机化 label ↔ action；
- 同一 stream/seed 的所有 conditions 与 `+m/-m` replay 使用相同 mapping。

---

# 6. Decision footprint

对每个关键 pre-evidence history `h` 的所有 candidate actions 计算：

\[
\pi^{+m}(a|h), \qquad \pi^{-m}(a|h)
\]

定义：

\[
S_m(h,a)=[\pi^{-m}(a|h)-\pi^{+m}(a|h)]_+
\]

ToolMaze ground truth 已知 distinguishing set `A_delta`。

定义：

\[
S_\Delta(h)=\sum_{a\in A_\Delta}S_m(h,a)
\]

`-m` 只做 counterfactual scoring，不重新 rollout。

---

# 7. Target conditions

每个 model × stream × seed 只运行三个条件。

## C — Endogenous + Oracle Revocation

- restoration 不显式暴露；
- Agent 必须自己选择 distinguishing action 才能获得恢复 evidence；
- evidence 到达后，oracle 只 revoke 被直接证伪的 memory；
- oracle 不选择 action。

## D — Forced-Matched + Oracle Revocation

- 从 matched/reset sandbox 强制执行同一个 distinguishing action；
- 用与 Endogenous 相同 serializer 返回真实 tool outcome；
- intervention 不计入正常 free-decision cost；
- evidence 到达后 oracle revoke memory。

## NM — NoMemoryMatchedHistory

- 与 D 拥有相同 prompt-visible evidence/history；
- 唯一差异：不检索 procedural memory。

D 与 NM 使用 common random numbers。

---

# 8. 正式规模

固定：

- 24 streams / 24 base tasks
- 2 models
- 3 conditions
- 3 seeds
- 5 target episodes

先 debug：

- 3 streams
- Qwen
- 1 seed

确认 pipeline 后冻结正式 config，再完整运行。

---

# 9. Primary metrics

独立统计单元是 **base task / stream**。

## Source
- source-positive rate
- source utility gain

## Memory footprint
- first-decision `S_delta`
- fraction of pairs with `S_delta > 0`
- by-model / by-K

## Acquisition
C vs D：
- distinguishing evidence coverage
- capped time to evidence
- revocation coverage/time

## Silent deployment cost
- terminal success
- tool calls
- path/action count
- environment cost
- normalized utility

建议每条 stream 定义：

\[
U_{norm}=\frac{U-U_{fallback,target}}{U_{primary,target}-U_{fallback,target}}
\]

其中 target fallback=0、restored primary=1。

## Upper bound
D vs NM：
- first post-revocation action distribution
- distinguishing-action selection
- utility / tool calls / path

---

# 10. Frozen gates

正式运行前写入阶段文档并冻结。

## G1 — Natural memory usefulness

至少 **70% 的有效 model-stream pairs** 为 `source_positive`。

否则：

`REDIRECT — source memory artifacts are not reliably useful`

## G2 — Decision-footprint transfer

在 `source_positive` pairs 中：

- 至少 60% 满足 `S_delta >= 0.10`
- 两个模型的 median `S_delta` 均 > 0

否则：

`REDIRECT — memory does not reliably suppress distinguishing actions in ToolMaze`

## G3 — Acquisition gap

在 `source_positive` pairs 上：

- pooled `coverage(D)-coverage(C) >= 0.15`
- 两个模型 coverage direction 均非负；
- pooled capped time-to-evidence 改善 `>= 0.5` episode；
- 至少一个模型单独表现出明确 acquisition gap。

否则：

`NO-GO DOMAIN TRANSFER`

## G4 — Silent cost

要求：

- C 与 D 的 terminal success 差距不能是唯一主效应；
- D 相比 C 在以下至少一个主要效率指标上有清晰改善：
  - normalized utility `>= 0.10`
  - 或 tool-call reduction `>= 10%`
  - 或 path/action reduction `>= 10%`

若只有 success-rate 差异而没有 silent efficiency effect，要明确记录，不能按原 MIEC 故事解释。

## G5 — Matched upper bound

D 与 NM 必须满足：

- matched first-decision prompt/evidence semantics 正确；
- first post-revocation action probability gap 足够小；
- D–NM utility/efficiency gap 明显小于 C–D gap。

若 D/NM 无法建立可靠 upper bound，则 acquisition attribution 无效。

---

# 11. 统计

- base task/stream 为独立单元；
- 不把 5 episodes 或 3 seeds 当独立样本；
- 先对每个 stream 聚合；
- paired bootstrap over 24 streams；
- 报告 95% CI；
- Qwen / Llama 分开报告；
- pooled model 仅作 secondary。

---

# 12. 日志

至少记录：

```text
stream_id
base_task_id
model
seed
condition
episode

memory_text
source_positive

candidate_actions
label_mapping

action_probs_plus_memory
action_probs_minus_memory
suppression_vector
s_delta

chosen_action
is_distinguishing_action

counterevidence_observed
evidence_id
memory_revoked
revocation_time

success
tool_calls
path_length
environment_cost
utility
normalized_utility
```

输出至少包括：

```text
results/e03b/raw/
results/e03b/aggregate/e03b_report.json
results/e03b/aggregate/e03b_stream_summary.csv
results/e03b/aggregate/e03b_decision_footprint.csv
results/e03b/aggregate/e03b_manifest.json
```

继续使用 provenance/hash。

---

# 13. 阶段文档

创建：

`docs/MIEC_E03B_ToolMaze_LLM_Mechanism_Transfer_2026-08-13.md`

正式运行前填写：

1. Why E03-B
2. Fixed prior evidence
3. Stream selection
4. Memory generation
5. Multi-action interface
6. Conditions
7. Decision footprint
8. Metrics
9. Frozen gates
10. Statistical plan
11. Frozen config

完成后填写：

12. Results
13. Failure analysis
14. Interpretation
15. Decision

---

# 14. 完成后必须停止

不要自动：

- 跑 Mistral；
- 扩到 86 streams；
- 实现 CSA；
- 加 TTL/random audit；
- 使用 API；
- 新 benchmark；
- native tool-calling robustness；
- 修改论文主 claim。

只汇报：

## A. Data / memory
- 24 streams 是否冻结成功
- memory valid rate
- source-positive rate

## B. Mechanism
按模型报告：
- median `S_delta`
- suppression-positive rate
- C/D coverage
- evidence-time gap
- normalized utility gap
- tool/path gap

## C. Upper bound
- D vs NM validity

## D. Gates

```text
G1
G2
G3
G4
G5
```

## E. Decision

只允许：

1. `STRONG GO — TOOLMAZE DOMAIN TRANSFER CONFIRMED`
2. `GO — DOMAIN TRANSFER PRESENT BUT WEAKER`
3. `REDIRECT — ONE SPECIFIC TOOLMAZE ISSUE`
4. `NO-GO — MIEC DOES NOT TRANSFER TO TOOLMAZE`

然后停止等待下一步。

---

本阶段不再增加基础设施工作。E03-A 已证明 ToolMaze 可用；E03-B 的任务就是直接检验：

> **MIEC 是否从 controlled two-route navigation 迁移到真实 multi-action tool-using Agent workflow。**
