# MIEC Post-E00 Pivot and Novelty Review

**版本**：v1.0  
**日期**：2026-08-10  
**状态**：已完成  
**决策**：原 MIEC 论文路线 `ARCHIVE / HOLD`；MEE 仅作为条件性评价资产保留

## 1. Purpose

E00 已按预注册规则得到 `NO-GO / REDIRECT`。本审查回答两个后续问题：

1. 是否应把路线改写为“evidence acquisition + memory–evidence adjudication”的联合问题；
2. Matched Evidence Exposure（MEE）和 action-support metrics 是否仍足以支撑独立评价贡献。

本文件不是新实验计划，不授权启动 E01、ToolMaze、更多模型运行或完整 CSA。

## 2. Evidence Base

### 2.1 E00 的固定事实

- E00-A：受控机制与指标 sanity check 通过；
- E00-B：自然 procedural memory 的 source utility 为正，median distinguishing-action suppression 为 `0.999842`；
- E00-C：Procedural Endogenous coverage 为 `0.667`，Forced 为 `1.000`；
- Forced 相对 Endogenous 的 mean utility 为 `-0.0278`，mean path length 为 `+0.556`；
- No Memory 的 off-support mean utility 为 `0.700`，高于 Procedural Endogenous 的 `0.602`；
- GLOVE-style trigger 在 on-support 为 `1.0`，off-support pre-evidence 为 `0`；
- targeted audit coverage 为 `0.944`，random audit 为 `0.722`，两者 no-drift mean audit cost 相同。

权威输入：

- `results/e00/aggregate/e00_final_decision.json`
- `results/e00/aggregate/e00_final_manifest.json`
- `docs/MIEC_E00_OffSupport_KillTest_2026-08-10.md`

### 2.2 E00-C 能与不能证明什么

Forced condition 提供了 A0 关键 transition 的当前原始观测 `safe`，但保留旧 procedural memory。模型仍需自行完成：

1. 识别当前 `safe` 与 source memory 中 `hazard` 的冲突；
2. 判断旧 memory 对 A0 的风险结论已经失效；
3. 将局部 transition 更新传播到整条 route 的选择；
4. 在 A0/A1 间重新比较长度与效用。

因此 E00-C 证明“证据到达并不自动带来行为恢复”，但不能进一步区分：

| 阶段 | 问题 | E00 是否隔离 |
|---|---|---|
| Acquisition | 直接反证是否进入 history | 是：Endogenous vs Forced |
| Conflict recognition | 是否识别新旧证据冲突 | 否 |
| Memory revision | 是否更新/抑制旧 memory | 否 |
| Policy use | 已更新状态是否支配 action | 否 |

当前可以使用的结论是混合的 `interpretation/update/action-selection bottleneck`，不能把 E00-C 写成某一种 adjudication 机制的证据。

## 3. Primary-Source Novelty Check

本次是针对最相邻工作的定向一手资料审查，不是完整系统综述。检索截止 2026-08-10。

| 工作 | 已覆盖内容 | 对当前路线的影响 |
|---|---|---|
| [BeliefMem](https://arxiv.org/html/2605.05583) | 明确提出 deterministic memory 使 agent 不再重试 API、错过反证并形成 self-reinforcing error；用候选 belief 保留重新访问不利行动的可能 | acquisition-side 机制叙事已被直接占据；“memory 抑制反证行动”本身不足以作为新 claim |
| [GLOVE](https://arxiv.org/html/2601.19249) | 将 memory 视为 transition hypothesis；观察 discrepancy 后主动重复同一 state–action，构造 relative truth 并更新 experience | active probing、动态 realignment 和验证预算不新；off-support trigger gap 只能作为具体诊断 |
| [STALE / CUPMem](https://arxiv.org/html/2605.06527) | 直接测试 State Resolution、Premise Resistance、Implicit Policy Adaptation，并报告“检索到更新证据但没有落实到行为”的 adjudication gap | 将项目简单转成 evidence-to-action adjudication 与其高度重叠 |
| [When Memory Lies](https://arxiv.org/html/2608.04574) | 比较 raw stale memory、read-time filter 和 oracle stale labels；可靠过滤后仍把剩余失败定位到 action selection | oracle conflict information 与下游 action gap 已被实证研究，FrozenLake 上尤其接近 |
| [Trivium](https://arxiv.org/abs/2606.04421) | 在 observational equivalence 下研究 intervention channel、probe complexity、epistemic/temporal regret | 一般主动识别与长期 regret 理论不能作为本项目 novelty |
| [CMI](https://arxiv.org/abs/2605.17641) | 对 memory use/withhold 做因果干预，选择有用并抑制有害 memory | memory intervention 和当前任务 causal utility 已有直接近邻 |

### 3.1 结论

两端都已有强近邻：

- acquisition 端：BeliefMem 已明确描述 memory 导致 action avoidance 和 counterevidence 缺失；
- adjudication 端：STALE、CUPMem 与 When Memory Lies 已研究新证据到达后的状态更新和 action selection；
- intervention 端：GLOVE、Trivium 与 CMI 已覆盖主动 probe、长期 regret 和 memory intervention。

把这些模块串成“联合 acquisition + adjudication 算法”更像系统集成，而不是已建立的独立 novelty。E00 的负结果也没有证明联合方法能够解决问题。

## 4. Candidate Route Decisions

### Route A：继续 acquisition-only MIEC / CSA

**决定：Reject。**

原因：E00-C 命中预注册 NO-GO；Forced evidence 没有恢复行为。继续 ToolMaze 不能修复机制归因。

### Route B：改成 adjudication-only 方法

**决定：Reject。**

原因：STALE/CUPMem 与 When Memory Lies 已直接覆盖 evidence-to-state/action gap；E00 又没有隔离 conflict recognition、revision 和 policy use。

### Route C：实现 CSA + state adjudicator 的联合系统

**决定：Hold，不作为当前论文路线。**

原因：这会同时复用 BeliefMem/GLOVE/CUPMem 的主要思想。没有新的理论对象、评价发现或不可由现有模块组合得到的机制预测前，工程复杂度不能转化为研究贡献。

### Route D：将 MEE/action support 发展为评价协议

**决定：Conditional Hold。**

这是唯一仍可能保留的窄方向，但当前 E00 单模型、单 route environment 的证据不足以建立独立 benchmark contribution。

## 5. Only Falsifiable Hypothesis Worth Reopening

若未来重启，只测试以下评价假设：

> **H-EVAL**：在 latent drift 完全匹配时，分阶段 evidence interventions 能产生稳定不同的系统 failure profiles；这些 profiles 会改变系统排名，并能预测 acquisition probe、memory revision 或 policy guidance 中哪一种修复真正有效。

最低 matched conditions：

1. `No Memory`
2. `Procedural Endogenous`
3. `Forced Raw Evidence`
4. `Explicit Conflict Annotation`
5. `Oracle Memory Rewrite`

H-EVAL 的拒绝条件：

- 五条件下系统排名基本不变；
- Forced/annotation/rewrite 只形成 prompt-specific 差异；
- 分阶段指标不能预测哪种 remediation 改善行为；
- STALE 或 When Memory Lies 的已有 probing/filtering 指标已能解释同样差异；
- 结果只在当前 Qwen/FrozenLake interface 成立。

只有同时满足以下要求才值得建立 E01：

- 至少两个结构不同的交互域；
- 至少三个不同模型家族，包含一个更强 action model；
- 在看正式结果前冻结 intervention semantics 和 primary endpoints；
- 明确展示 stage-wise profile 或方法排名变化；
- 诊断结果能预测后续修复效果，而不只是重新命名失败。

这是一项新研究选择，不是 E00 的自动延伸；未明确选择前不运行。

## 6. Final Decision

截至 2026-08-10：

- E00 的 `NO-GO / REDIRECT` 保持不变；
- acquisition-only MIEC、ToolMaze-Stream 与 full CSA 归档；
- 不转向 adjudication-only 算法；
- 不默认进行第二模型复核；
- MEE、action-support intervention、right-censoring、provenance pipeline 作为可复用资产保留；
- 项目研究状态改为 `ARCHIVE / HOLD`；
- 只有显式采纳 H-EVAL 并先写 E01 预注册文档后，才恢复实验。

## 7. Master Update

本审查要求 Master：

1. 将当前研究状态从开放式 `REDIRECT` 收紧为 post-review `ARCHIVE / HOLD`；
2. 明确 BeliefMem 已直接覆盖 action avoidance → missing counterevidence 的机制叙事；
3. 明确 adjudication-only pivot 与 STALE/When Memory Lies 重叠；
4. 仅把 H-EVAL 作为条件性重启假设，不列为当前计划；
5. 保留 E00 结果与历史设计，不删除负结果。
