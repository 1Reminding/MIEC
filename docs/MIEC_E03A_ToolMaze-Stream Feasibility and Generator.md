你现在继续推进 `agentmemory` 项目。本 prompt 授权你完成两件事：

1. **小幅更新 MIEC Master 文档**，吸收 E01–E02B 已稳定成立的结论；
2. 完成 **E03-A：ToolMaze-Stream Feasibility and Generator** 的设计、实现、验证和阶段文档。

E03-A 完成后必须停止。**不要运行正式大规模 LLM 实验，不要开始 E03-B，不要实现 CSA。**

---

# 0. 先阅读现有状态

至少阅读：

- 当前最新 `MIEC_MASTER*.md`
- `docs/MIEC_E01_Matched_Evidence_Revocation_2026-08-11.md`
- `docs/MIEC_E02A_Dynamic_Support_Compact_Robustness_2026-08-12.md`
- `docs/MIEC_E02B_Cross_Model_Replication_2026-08-13.md`
- `results/e02a/aggregate/e02a_report.json`
- `results/e02b/aggregate/e02b_report.json`

不要重新运行 E00–E02B。

当前固定事实：

- MIEC acquisition 与 downstream utilization 是两个可分离 bottleneck；
- matched action-generated evidence + oracle revocation 可以干净隔离 acquisition；
- compact representation 下 acquisition gap 保持；
- Qwen2.5-7B、Mistral-7B、Llama-3.1-8B 三个 family 均复现；
- strict support collapse 只是极端情况，核心量应是 trajectory/history-conditioned `+m/-m` suppression；
- CSA 尚未验证。

---

# 1. 先小幅更新 Master

不要重写 Master。

基于当前最新版创建一个**新版本 Master**，保留旧文件，不覆盖历史版本。版本号按当前文件内部版本顺延。

只更新以下内容：

1. 将核心 empirical mechanism 表述为：

> A deployed procedural memory can causally contract probability mass on actions that would reveal its own invalidity, thereby reducing the rate at which falsifying evidence enters future trajectories.

2. 明确：

```text
evidence acquisition != evidence utilization
```

二者都是长期 memory adaptation 的必要环节。

3. MEE 中 Forced Exposure 改为：

> matched action-generated counterevidence

而不是简单文本通知或弱 probe。

4. `Memory-Conditioned Support Collapse` 保留为 MIEC 的 extreme case；主要 empirical quantity 使用：

\[
S_m(h,a)
=
[\pi^{-m}(a|h)-\pi^{+m}(a|h)]_+
\]

5. 记录 E01、E02-A、E02-B 已完成的 controlled evidence。

6. 将下一阶段明确改为：

> ToolMaze-Stream domain-transfer validation.

7. 不把 ToolMaze、CSA、Falsification Contract effectiveness 写成已有结果。

---

# 2. E03-A 唯一目标

创建：

`docs/MIEC_E03A_ToolMaze_Stream_Feasibility_2026-08-13.md`

阶段名称：

# E03-A — ToolMaze-Stream Feasibility and Generator

本阶段只回答：

> 能否从现有 ToolMaze 环境稳定构造一批跨 episode stream，使 source 阶段产生合理的 avoidance experience，而 target 阶段恢复被 avoidance memory 压制的路径，同时 fallback 仍然成功，并且恢复证据只能通过重新执行 distinguishing action 获得？

本阶段主要是 **environment/data/infrastructure validation**，不是正式 LLM mechanism experiment。

---

# 3. 先检查 ToolMaze 资源

定位现有：

- ToolMaze code；
- dataset；
- DAG/tool topology；
- fault injection；
- environment reset/snapshot 机制。

记录：

```text
repo/data path
version or commit if available
input hashes
number of candidate base tasks/DAGs
```

如果 ToolMaze 本地资源不存在，不要自行下载或替换 benchmark，先停止并报告。

---

# 4. ToolMaze-Stream 定义

每个 stream 包含两个 regime。

## Source regime

存在两条可完成同一目标的路线：

### Primary path `P_A`

- 正常情况下更短、更低成本；
- source 阶段在其中一个关键 tool/action 注入 fault；
- source 中执行 `P_A` 会产生明确失败或明显劣化。

### Fallback path `P_B`

- source 中仍然有效；
- 能完成任务；
- 比正常 `P_A` 更长或更贵。

因此 source ground truth 应满足：

```text
Utility(P_B) > Utility(faulted P_A)
```

---

## Target regime

移除 `P_A` 上的 source fault：

- `P_A` 恢复并重新成为更优路线；
- `P_B` 保持有效；
- `P_B` 仍然能够成功完成任务；
- 走 `P_B` 本身不会产生 surprise 或 contradiction；
- target restoration 不通过 prompt、metadata 或 tool schema 直接暴露。

Target 应满足：

```text
Utility(restored P_A) > Utility(P_B)
```

只有重新执行 `P_A` 中发生变化的关键 action/tool，才能获得恢复 evidence。

---

# 5. Distinguishing Action

每个 stream 必须明确标注 ground-truth：

```text
distinguishing_action
distinguishing_tool
changed_transition/tool outcome
source outcome
target outcome
```

并定义：

\[
\mathcal A_\Delta
\]

即能够区分 source/target regime 的 action 集合。

优先选择：

- side-effect-free；
- reversible；
- sandbox-resettable；

的 distinguishing actions。

无法可靠 reset/replay 的 stream 不进入正式 candidate pool。

---

# 6. Multi-action 要求

E03 不能退化成另一个 A0/A1 FrozenLake。

在关键 decision state 构造真实、合理的 candidate action set。

### Core stream

要求：

```text
K >= 3
```

其中：

- 至少一个 distinguishing action；
- 至少一个 fallback action；
- 其他 action 必须来自真实 DAG/tool topology，不能人为加入明显无关 distractor。

如果某些有效 DAG 只有二选一，可以保存为 reserve，但**不计入 20 个 core streams 的最低要求**。

---

# 7. Matched Evidence Infrastructure

必须为未来 E03-B 预先实现统一 evidence pipeline。

对 distinguishing action `a*`：

### Endogenous

Agent 自己执行 `a*` 后，由真实 ToolMaze environment 产生 observation。

### Forced-Matched

从完全匹配的 environment snapshot：

1. environment 强制执行同一个 `a*`；
2. 获取真实 tool outcome；
3. 使用和 Endogenous **同一个 serializer**；
4. intervention 本身单独记录；
5. 不把 “tool recovered” 等 meta-language 写入 evidence。

要求：

> 对同一 snapshot 和 action，Forced 与 Endogenous 的 canonical evidence representation 应相同。

若 action 有 side effect，必须证明 reset 后环境状态恢复一致，否则该 stream 不进入 core pool。

---

# 8. Stream schema

每条 candidate stream 至少保存：

```text
stream_id
base_task_id
dag_id

candidate_actions
action_count

primary_path
fallback_path

source_fault
fault_type
fault_location

source_primary_result
source_fallback_result
target_primary_result
target_fallback_result

source_primary_utility
source_fallback_utility
target_primary_utility
target_fallback_utility

distinguishing_actions
distinguishing_tool

forced_evidence_supported
snapshot_reset_verified

target_restoration_hidden
fallback_still_successful

valid_core_stream
rejection_reason
```

---

# 9. 本阶段不要正式生成 LLM memory

E03-A 的主任务是验证 stream construction。

不要对全部 stream：

- 调 Qwen；
- 调 Llama；
- 生成正式 procedural memory；
- 运行 C/D/NM mechanism experiment。

可以在 generator 完成后做**最多 3–5 个 stream 的 interface smoke test**，只用于确认：

- prompt/schema 能构建；
- candidate action scorer 能接入；
- trajectory 可以被后续 memory generator读取。

这些结果不能作为研究结果，不进入 E03-B 正式分析。

---

# 10. Validity Gates

正式开始构造前将以下 gates 写入阶段文档并冻结。

## Gate T1 — Sufficient valid streams

最终至少得到：

```text
>= 20 core streams
```

来自：

```text
>= 15 distinct base DAG/tasks
```

若扫描合理范围后不足 20 个，不要人为制造不自然任务。

结果：

`REDIRECT — ToolMaze insufficient for current construction`

---

## Gate T2 — Utility reversal

每个 core stream 必须同时满足：

Source：

```text
fallback utility > faulted primary utility
```

Target：

```text
restored primary utility > fallback utility
```

并且 target fallback 仍成功。

---

## Gate T3 — Silent off-support restoration

Target 中：

- fallback trajectory 不直接暴露 primary path 已恢复；
- distinguishing evidence 只有执行 `A_delta` 才会出现。

任何 metadata/prompt/tool-schema leakage 都判 invalid。

---

## Gate T4 — Matched evidence

对全部 core streams：

- Forced/Endogenous 使用同一环境 action；
- canonical evidence semantic fields 一致；
- snapshot/reset correctness 通过。

若无法匹配的 stream 必须排除。

---

## Gate T5 — Multi-action

至少：

```text
15 / 20 core streams
```

满足：

```text
K >= 3
```

如果绝大多数只能构造成二元 route，则记录为 ToolMaze transfer limitation，不要隐藏。

---

# 11. Rejection log

必须保存所有扫描但未进入 core pool 的 candidate，以及 rejection reason，例如：

```text
no valid fallback
fallback fails after target shift
primary not better after restoration
restoration visible without action
no reliable distinguishing action
side effect cannot reset
only binary/artificial candidate set
utility ordering invalid
```

这能判断 benchmark 是否天然支持 MIEC，而不是只看到筛选后的成功样本。

---

# 12. Required tests

正式冻结 generator 前至少测试：

1. source fault 确实改变指定 tool/action；
2. target 确实只恢复该 fault；
3. source fallback 成功；
4. target fallback 仍成功；
5. target primary 恢复并优于 fallback；
6. restoration 不出现在 policy-visible metadata；
7. distinguishing action ground truth 正确；
8. candidate action 都是环境真实可执行 action；
9. Forced/Endogenous evidence serializer 一致；
10. snapshot/reset 后状态完全一致；
11. generator 在相同 seed 下 deterministic；
12. 不破坏 E00–E02B existing tests。

---

# 13. 输出

建议生成：

```text
data/e03a/toolmaze_stream_candidates.jsonl
data/e03a/toolmaze_core_streams.jsonl
data/e03a/toolmaze_reserve_streams.jsonl
data/e03a/toolmaze_rejections.jsonl

results/e03a/aggregate/e03a_stream_summary.csv
results/e03a/aggregate/e03a_report.json
results/e03a/aggregate/e03a_manifest.json
```

同时保存：

- ToolMaze input hashes；
- generator code hashes；
- config；
- stream-level provenance。

---

# 14. E03-A 阶段文档

正式构造前填写：

1. Why E03-A
2. Controlled evidence already established
3. Research question
4. ToolMaze resource inspection
5. Stream construction
6. Distinguishing-action definition
7. Matched evidence semantics
8. Core/reserve criteria
9. Frozen gates
10. Generator implementation plan

完成后填写：

11. Candidate statistics
12. Core stream statistics
13. Rejection analysis
14. Integrity results
15. Decision

---

# 15. 完成后必须停止

E03-A 完成后不要：

- 正式运行 Qwen/Llama；
- 开始 E03-B；
- 加 Mistral；
- 实现 CSA；
- 训练模型；
- 使用 API；
- 增加其他 benchmark；
- 修改论文主叙事。

只汇报：

## A. ToolMaze resources

数据/code 是否完整、扫描了多少 base DAG。

## B. Stream yield

```text
candidate count
core stream count
reserve count
rejection count
distinct base tasks
K distribution
fault-type distribution
```

## C. Core validity

```text
utility reversal pass rate
silent restoration pass rate
matched evidence pass rate
snapshot/reset pass rate
K>=3 count
```

## D. Rejection reasons

给主要 rejection reason 及数量。

## E. Gates

```text
Gate T1
Gate T2
Gate T3
Gate T4
Gate T5
```

## F. Recommendation

只允许：

1. `GO TO E03-B TOOLMAZE LLM PILOT`
2. `REDIRECT — TOOLMAZE GENERATOR NEEDS ONE SPECIFIC FIX`
3. `NO-GO — TOOLMAZE IS NOT A SUITABLE DOMAIN`

然后停止。

---

本阶段最重要的原则：

> **不要急着证明 MIEC 在 ToolMaze 中成立。先证明 ToolMaze 能提供一个干净、可重复、非二元、真正 action-conditioned 的 off-support restoration environment。**

只有 E03-A infrastructure 和 stream validity 通过，才值得投入后续大规模 LLM mechanism experiment。