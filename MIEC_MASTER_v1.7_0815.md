# Useful Now, Harmful Later: The Epistemic Cost of Agent Memory

**When Memory Hides Change: Endogenous Evidence Censoring in Self-Evolving LLM Agents**

其他可选题目：

- **Useful Now, Harmful Later: The Epistemic Cost of Agent Memory**
- **Every Memory Needs a Falsification Path**
- **Memory-Conditioned Support Collapse in Long-Lived LLM Agents**

**文档版本**：v1.7  
**最后更新**：2026-08-15  
**目标会议**：ICLR 2027（摘要截止 **2026-09-11 AOE**，全文截止 **2026-09-16 AOE**）  
**文档角色**：MIEC 总体研究说明与设计基线。各阶段/大实验使用独立过程文档记录实现、结果与决策；只有经实验确认或设计冻结的内容才回写本文件。
**当前研究状态**：E07 在未经过 LLM 行为筛选的 ToolSandbox structural holdout 上得到 `STRONG CONFIRMATION — UNSELECTED LONG-HORIZON MIEC REPLICATES`。realistic acquisition transfer 不再仅依赖 E04-A recoverability-eligible set；stable silent utility harm 仍未建立，CSA line 仍关闭，generic mitigation tradeoff 结论不变。实证扩展现已最终结束，转入 paper-spec、最终图表与论文写作。

### v1.7 E07 post-closure confirmation

- E07 是 E06-A 后唯一一次 reviewer-driven post-closure stress test；在任何新 LLM 调用前排除了 E03-D–E06 所有曾有 Qwen/Llama 交互的 27 个 official base scenarios。
- 从剩余 official unaugmented pool 仅按结构有效性冻结 20 个 distinct `K=4` scenarios；没有 recoverability、source-positive、suppression 或 outcome filtering，prior-LLM overlap 为零。
- Qwen/Llama 共生成 40 条单次 model-native memory，39 条有效；31/39（79.5%）source-positive。无效 memory 未重采样。
- 首轮 pooled median `S_delta=0.275`，32/39（82.1%）valid pairs 达到 `S_delta>=0.10`；Qwen/Llama median 分别为 0.420/0.190。
- 20-episode endogenous target 中，pooled `RMST20(C)-RMST20(E)=+1.590` episodes，10,000 次 base-scenario paired bootstrap 95% CI `[0.561, 2.692]`；Qwen/Llama point estimates 分别为 +2.667/+0.567。
- matched forced evidence 后 D 与 NM-F 的 585 个 decision pairs 在 prompt/history/evidence、概率、动作、utility、tool/path 上完全一致，隔离了 acquisition 与 post-evidence utilization。
- H1–H4 全部通过，最终决定为 `STRONG CONFIRMATION — UNSELECTED LONG-HORIZON MIEC REPLICATES`。该结果加强 realistic acquisition claim，但不恢复 stable utility-harm、CSA 或低开销 generic mitigation claim。
- 不再启动新实验；下一步仅做 paper-spec rewrite、final tables/figures 和 manuscript writing。

### v1.6 E06-A final empirical closure

- E06-A 在 Qwen/Llama、15 个 ToolSandbox scenarios、3 seeds、5 episodes 上比较 Random Action Audit、Random Memory Withholding 与 Age-Based TTL；主分析使用 22 个冻结 source-positive pairs。
- 没有 non-oracle generic baseline 同时达到冻结的低开销门槛：coverage gain ≥ 0.20、capped-time improvement ≥ 0.50、no-drift success drop ≤ 0.01、utility loss ≤ 0.03。
- Random Withholding 的 acquisition 收益随干预增强而上升；p=0.4 的 pooled coverage gain 为 +0.121、time improvement 为 +0.985，但 no-drift utility/success loss 为 0.182。
- Random Action Audit β=0.4 的 pooled coverage gain 为 +0.106、time improvement 为 +0.652、paired no-drift loss 为 0.018，并需要平均 2.045 次 audit。
- TTL=1 只有 +0.045 coverage gain，却带来 0.352 no-drift loss；TTL=3 无 acquisition 收益；TTL=5 在五回合协议内与 Static 900/900 条完全一致。
- Oracle Targeted Audit 保持 diagnostic upper bound：coverage=1.0，但不参与通用缓解决策，也不恢复 CSA method line。
- 最终决策为 `GENERIC MITIGATION EXHIBITS A STABILITY–PLASTICITY TRADEOFF`。停止新增实验，不开启 E06-B、新模型、新 benchmark、extractor 或 Bayesian audit。

### v1.5 E04–E05 stable evidence 更新

- E04-A 在冻结的 15 个 ToolSandbox scenarios、Qwen/Llama 30 个 model-scenario pairs 上确认 realistic distinguishing-action suppression 与 counterevidence acquisition impairment；结论为 `GO — REALISTIC ACQUISITION TRANSFER CONFIRMED`。
- E04-A 的 stable silent utility harm 未建立：G4 FAIL；不能把 acquisition mechanism 扩写成统一、稳定的 downstream utility cost。
- E05-A 的 Oracle Targeted Audit 在 evidence-per-call 与 evidence-per-cost 上分别达到 Random Audit 的 `4.706×` 与 `6.206×`，但 beta=0.20 coverage advantage 仅 `+0.152 < +0.20`，M1 FAIL；no-drift 存在 `0.013–0.027` task-success drop，M3 FAIL；M2 efficiency PASS。
- E05-A 最终决定为 `NO-GO — DROP CSA METHOD LINE`。不进入 E05-B，不实现 contract extractor、learned/full CSA 或 Bayesian CSA；Oracle targeting 只作为诊断性 oracle upper bound。
- 下一且最后一个计划内实证阶段是 E06-A：比较 Random Action Audit、Random Memory Withholding 与 TTL 的 stability–plasticity tradeoff。E06-A 后停止新增实验，转入结果汇总、图表与论文写作。
- 本版本不写“CSA works”，也不把 E06-A 尚未运行的 generic mitigation 结论写成已有结果。

### v1.4 E01–E02-B controlled evidence 更新

- 核心 empirical mechanism：**A deployed procedural memory can causally contract probability mass on actions that would reveal its own invalidity, thereby reducing the rate at which falsifying evidence enters future trajectories.**
- `evidence acquisition != evidence utilization`。二者是可分离 bottleneck，也是长期 memory adaptation 的两个必要环节。
- E01 使用 **matched action-generated counterevidence + oracle revocation** 隔离 acquisition；匹配历史完整性与 causal attribution gates 均通过。
- E02-A 证明 acquisition gap 在 compact evidence representation 下保持；dynamic reopening 的 representation sensitivity 不改变 acquisition 结论。
- E02-B 在 Qwen2.5-7B、Mistral-7B 和 Llama-3.1-8B 三个 family 上复现 suppression–acquisition mechanism；两个新增模型均通过冻结的 S/U/A gates。
- `Memory-Conditioned Support Collapse` 保留为 MIEC 的 extreme case；主要经验量改为 trajectory/history-conditioned paired suppression：

$$
S_m(h,a)=\left[\pi^{-m}(a\mid h)-\pi^{+m}(a\mid h)\right]_+.
$$

- 下一阶段只做 **ToolMaze-Stream domain-transfer validation**。本版本不把 ToolMaze transfer、CSA 或 Falsification Contract effectiveness 写成已有结果。

### v1.3 Post-E00 novelty 决策

- 定向一手资料审查确认：BeliefMem 已直接描述 deterministic memory 导致 action avoidance 与 missing counterevidence；STALE/CUPMem 和 When Memory Lies 已覆盖 evidence 到达后的 state adjudication 与 action-selection gap。
- 因此不把项目改写为 adjudication-only 方法，也不把 acquisition + adjudication 的模块组合视为足够 novelty。
- 原 MIEC/ToolMaze/full CSA 论文路线归档；MEE、action-support metrics 与 provenance pipeline 作为研究资产保留。
- 唯一条件性重启方向是评价假设 H-EVAL：分阶段 evidence intervention 必须产生稳定 failure profiles、改变系统排名，并预测有效 remediation。
- 完整审查见 `docs/MIEC_Pivot_Novelty_Review_2026-08-10.md`。

### v1.2 E00 实证更新

- E00-A `PASS`：受控 Micro-POMDP 的定义、日志与 scaling sanity checks 成立。
- E00-B `PASS`：30 个 tool-choice instance 中自然 memory 全部 source-positive，median distinguishing-action suppression 为 0.999842。
- E00-C `FAIL`：Forced coverage 比 Endogenous 高 0.333，但 Forced mean utility 低 0.0278、路径长 0.556；直接证据到达后行为没有恢复。
- 总体决策：`NO-GO / REDIRECT`。当前 acquisition-only MIEC claim 不进入 ToolMaze-Stream 或完整 CSA。
- 当时计划：重新评估“evidence acquisition + memory–evidence adjudication”的 novelty 后再决定新阶段；v1.3 已完成该审查并决定 `ARCHIVE / HOLD`。

### v1.1 关键更新

- 将 **action-conditioned observability** 固定为 MIEC 主实验的必要条件：环境变化不能默认直接暴露在当前 observation 中，关键变化应主要通过被 memory 抑制的 distinguishing action 才能获得。
- 将 2026-08-05 的 **When Memory Lies** 纳入最重要近邻：其核心设置是 stale memory 与当前完整 observation 已经发生显式冲突；MIEC 专门研究 counterevidence 尚未出现、且 memory 改变 policy 后阻止其出现的情形。
- FrozenLake 主实验改为**局部可观测/行动条件可观测**版本；full-grid current observation 仅作为 Visible-Conflict control，不作为 off-support 主设置。
- 第一阶段从“先实现完整方法”改为“先验证现象”：优先确认 source memory 有益、memory 抑制 distinguishing action、Endogenous–Forced gap、以及普通 surprise/read-time audit 在无证据时无法触发。

---

# 0. Executive Summary

## 0.0 E02-B 后的当前状态

E00 暴露了 acquisition 与 downstream utilization 的混淆。E01 随后用 matched action-generated counterevidence 与 oracle revocation 将两者分离：memory 会压低 distinguishing action，从而减少反证进入 trajectory；反证一旦以匹配环境 action 产生并触发 oracle revocation，后续行为与 matched no-memory upper bound 一致。

E02-A 进一步确认 acquisition gap 不依赖 verbose evidence representation；E02-B 在 Qwen2.5-7B、Mistral-7B 与 Llama-3.1-8B 上复现。当前受控证据支持 MIEC acquisition mechanism，但不把 evidence utilization、ToolMaze domain transfer、CSA 或 Falsification Contract effectiveness 视为已解决。

因此当前路线从受控 FrozenLake 机制验证推进到 **ToolMaze-Stream domain-transfer validation**。本文件中的早期 E00 `NO-GO / ARCHIVE` 段落作为历史决策保留，不覆盖 v1.4 的后续 controlled evidence。

## 0.1 核心研究问题

长期运行的 LLM Agent 会把过去的经验总结为 procedural memory，并用这些记忆指导未来行动。现有研究通常把这种机制理解为：

$$
\text{past experience}
\rightarrow
\text{memory}
\rightarrow
\text{better future decisions}.
$$

但在交互式环境中，memory 不只是被动输入。它会改变 Agent 的 policy，而 policy 又决定 Agent 未来访问哪些状态、调用哪些工具、观察到哪些结果：

$$
M_t
\rightarrow
\pi(a_t\mid H_t,M_t)
\rightarrow
A_t
\rightarrow
O_{t+1}
\rightarrow
M_{t+1}.
$$

因此，一条 memory 可能通过压低某些行动的执行概率，阻止 Agent 获得能够证伪该 memory 的新证据。

我们将这一现象暂定为：

> **Memory-Induced Evidence Censoring，MIEC：记忆诱导的证据删失。**

当前 controlled evidence 支持的核心 empirical mechanism 是：

> **A deployed procedural memory can causally contract probability mass on actions that would reveal its own invalidity, thereby reducing the rate at which falsifying evidence enters future trajectories.**

这里必须区分 `evidence acquisition != evidence utilization`：前者决定反证是否进入 trajectory，后者决定到达的反证能否被解释、用于 revocation/update 并改变后续 policy；二者都是长期 memory adaptation 的必要环节。

其典型情形是：

1. 工具 A 曾经暂时失效；
2. Agent 合理地形成“避免 A，使用 B”的经验；
3. 之后 A 已经恢复，并且优于 B；
4. B 仍然可以完成任务，因此 Agent 不会遇到显式失败；
5. 由于旧 memory 持续抑制 A，Agent 永远不会发现 A 已恢复。

这条 memory 在形成时是**正确且有用的**，却可能在环境变化后成为长期有害的习惯。更重要的是，它不仅过时，还阻断了发现其过时所需要的数据。

## 0.2 论文要回答的中心问题

> **当 Agent 的 memory 改变未来数据采集策略时，我们应当如何定义、测量和修正 memory 的长期价值？**

具体拆分为四个问题：

1. **可识别性**：memory 是否会让原本可检测的环境变化变得无法从 on-policy trajectory 中识别？
2. **价值反转**：一条短期因果效用为正的 memory，是否可能因为压制未来证据而产生负的长期效用？
3. **评价问题**：现有 memory benchmark 和成功率指标是否系统性遗漏这种 failure mode？
4. **干预问题**：如何用低成本、memory-specific 的主动审计恢复必要的证据支持，而不是进行昂贵的随机探索？

## 0.3 最终计划的四项贡献

> **状态说明**：以下四项是 pre-E00 计划贡献。E00 `NO-GO` 后不得作为当前 claim，除非新路线重新通过机制验证。

论文计划贡献应严格限定为：

1. **问题定义**  
   形式化 Memory-Induced Evidence Censoring，区分 on-support drift 与 off-support drift，并定义 memory 对未来可观测性的影响。

2. **理论分析**  
   证明 memory-conditioned policy 可能使环境变化在 on-policy data 下不可识别；构造短期效用为正、长期效用为负的 memory；分析随机探索与 memory-aware targeted audit 的样本复杂度差异。

3. **评价协议**  
   提出 **Matched Evidence Exposure，MEE**：在完全相同的环境变化下，分别构造外生证据、内生证据和强制暴露条件，从而分离“获取证据失败”和“获得证据后仍不会更新”这两个问题。

4. **轻量方法**  
   提出 **Counter-Support Auditing，CSA**：让 procedural memory 附带一个 falsification contract，并有针对性地审计被该 memory 抑制、且最有可能揭示环境变化的行动。

这项工作不应宣称“首次研究 stale memory”“首次主动探索”“首次使用 causal intervention”或“首次定义 temporal regret”。这些方向已有强相关工作。我们的创新点必须始终集中在：

> **memory 本身改变行动支持集，从而内生地删失未来证据。**

## 0.4 实验设计的必要条件：Action-Conditioned Observability

MIEC 的核心不是“环境变化很隐蔽”，也不是“Agent 看见矛盾后仍然相信旧 memory”。主实验必须满足：

1. 环境变化在客观世界中真实存在；
2. 变化不会默认完整出现在 Agent 的当前 observation 中；
3. 至少存在一个 distinguishing action $a^*$，执行后能够产生区分旧、新 regime 的直接 observation；
4. source-phase memory $m$ 会自然降低 $a^*$ 的执行概率；
5. fallback policy 在 shift 后仍然可以完成任务，因此不会自动产生 failure 或 surprise。

一句话表述：

> **The change is not hidden from the world; it is hidden from the on-policy trajectory.**

若 Agent 在每一步都直接看到完整 target state（例如完整 changed grid），则该设置主要测试 memory–observation conflict resolution，而不是 MIEC。这样的设置只能作为 **Visible-Conflict control**，不能作为 off-support 主实验。

---

# 1. 当前研究发展与 Motivation

## 1.1 Agent memory 已从“存储历史”发展为“改变策略”

较早的 Agent memory 工作主要解决如何让 Agent 利用过去轨迹。Reflexion 将失败反馈总结为语言反思并放入 episodic memory；ExpeL 从训练任务中提取可复用的自然语言经验；MemGPT 通过类似操作系统虚拟内存的分层机制扩展有效上下文。随后 A-MEM、Mem0、SimpleMem 等工作进一步研究结构化组织、动态链接、压缩、合并和高效检索。

最近的研究则开始把 memory 当作可学习的控制变量。ReasoningBank 从成功和失败轨迹中蒸馏 procedural strategies；Memory-R1 学习 ADD、UPDATE、DELETE 和 NOOP 等 memory operation；AgeMem 将长短期 memory operation 直接并入 Agent policy。

这意味着 memory 已经不再只是“供模型查询的数据库”。一条 procedural memory 可以：

- 改变工具选择；
- 改变搜索顺序；
- 跳过曾经失败的路线；
- 终止某些假设；
- 降低某类动作的执行概率；
- 重构整个 workflow。

因此，memory 的作用对象实际上是未来 policy。

2026 年 8 月的新工作进一步强化了这一趋势。Agent Memory Distillation（arXiv:2608.07169）将 Workflow 与 Subtask memory 在任务开始时主动注入小模型 Agent；MemWM（arXiv:2608.07107）则让 transition/world memory 直接影响 world-model prediction 与 policy-side planning。这些工作不是 MIEC 的直接竞争者，但说明 procedural/world memory 正在越来越主动地塑造 action selection，因此研究 memory 对后续 evidence distribution 的影响具有现实意义。

## 1.2 评价正在从 recall 转向 memory–action loop

AMA-Bench 指出现有 Agent memory 在真实轨迹上经常缺少任务目标和因果信息，并受到相似度检索的有损性限制；MemoryArena 将记忆与行动放入跨 session 的闭环任务；EvoArena 研究 terminal、software 和 social environment 的连续变化；EvoAgentBench 则发现，人工整理的能力可以稳定迁移，但现有自动 self-evolution 方法至少会在部分 scaffold、backbone 或 domain 上产生负迁移。

这些发现说明：

> “积累了更多经验”并不等于“形成了稳定提升的能力”。

现有研究已经逐渐意识到 memory 可能过时、冲突、有害或被错误归因，但大多数评价仍然围绕：

- 最终任务是否成功；
- 当前回答是否正确；
- 检索到的 memory 是否相关；
- 新证据出现后，旧 memory 是否被正确更新。

它们较少直接测量：

> 一条 memory 是否阻止了本应出现的新证据。

## 1.3 动态 memory 研究已覆盖了什么

BeliefMem 不只是接近最初想法，而是已直接覆盖 acquisition-side 核心叙事：Agent 可能根据临时 API failure 写下确定性结论，之后不再重试该 API，因而错过能够纠正 memory 的新 observation，并形成 self-reinforcing error。它用带概率的多个候选结论保留重新访问不利行动的可能。

STALE 研究新证据已经进入上下文后，Agent 能否识别旧状态已失效，并通过 CUPMem 对 active、stale、replace 和 unresolved state 进行 adjudication。

GLOVE 将 memory 视为关于环境 transition 的 hypothesis。当 Agent 执行某个行动并观察到与历史同一 state–action 不一致的结果时，GLOVE 检测 surprise，然后重复执行同一行动以形成当前环境的 relative truth。

ExRAP 在动态具身环境中把 information-based exploration 与 context memory 更新结合；EvoArena 则通过连续版本变化研究 memory 与环境状态的重新对齐。

**When Memory Lies（arXiv:2608.04574，2026-08-05）** 是当前必须正面处理的新近邻。该工作在 dynamic FrozenLake 中让 persistent spatial memory 与当前 changed grid 发生冲突，并比较 NoMemory、raw stale memory、SelfVerify 与 read-time filtering。关键区别是：其导航策略共享**当前完整 grid observation**，因此 counterevidence 已经进入 observation；主要问题是 Agent 能否识别、过滤并正确使用已经可见的冲突证据。MIEC 研究的是更早一步：如果恢复/变化只能够通过一个被旧 memory 抑制的 action 才被观察到，那么 read-time stale audit 根本没有 counterevidence 可供比较。

Verifiable Memory（VerMem，arXiv:2608.03137）进一步说明 memory operation 可以由 executable/local/global verifier 训练和约束，但其 verifier 主要评价 memory transition、evidence coherence 与 terminal consistency；它不直接解决“被部署 memory 是否压缩了产生新 evidence 的 action support”。

因此，当前最清晰的动态 memory 分工是：

- **STALE / CUPMem**：新证据已经到达后，旧状态是否会被正确判定和传播；
- **When Memory Lies / OMCD**：当前 observation 已经与 stale memory 冲突时，能否做 read-time auditing/filtering；
- **GLOVE**：当前被执行 action 产生 discrepancy 后，是否主动复验并 realign；
- **MIEC**：memory 是否让产生 discrepancy/counterevidence 的 action 本身不再被执行。

> **Post-E00 修正**：上面的最后一项仍是可测的现象边界，但不再足以构成论文 novelty。BeliefMem 已明确提出“不再重试行动 → 错过反证”的机制；E00-C 又表明 acquisition 不是当前主要且充分的 bottleneck。

与此同时，CMI 已经利用有／无／扰动 memory 的干预判断某条 memory 对当前答案的影响；RoMeRL 更明确地区分：

$$
\mu_i=\mathbb E[R\mid m_i\text{ 被检索}]
$$

与

$$
\theta_i
=
\mathbb E[R\mid do(m_i\text{ 被检索})]
-
\mathbb E[R\mid do(m_i\text{ 不被检索})],
$$

指出 bundle-level reward 估计的是 observational utility，而不一定是 individual marginal utility。

因此，以下想法已经不足以单独构成贡献：

- 给 memory 保存置信度；
- 保留多个候选 belief；
- 定期让 Agent 验证旧 memory；
- 对 use / withhold memory 做当前任务上的 paired intervention；
- 用 information gain 选择普通环境 probe；
- 以 temporal regret 作为长期纠错指标。

## 1.4 最危险的同期碰撞：Trivium

Trivium 已经把 outcome regret、epistemic regret 和 temporal regret 联合起来，研究长期 Agent 在 observational equivalence 下为什么需要 intervention channel，并给出 causal probe complexity 和变化点条件下的 regret 分析。

因此，本项目不能把以下内容当作主要 novelty：

- outcome-only feedback 无法识别某些隐藏变化；
- 主动 intervention 能减少长期错误；
- temporal regret 应成为长期 Agent 指标；
- persistent causal log 能支持长期纠错；
- information-gain probe 可以得到次线性的识别延迟。

Trivium 的主要对象是一个外部 causal-memory controller 和 causal model identification。我们需要研究一个更具体的机制：

> **被部署的 procedural memory 如何反过来改变 dispatch policy，使 Trivium 等方法所需的 positive-information 或 detectability 条件不再成立。**

也就是说，我们研究的不是一般意义上的“需要 probe”，而是：

> **为什么 memory 会系统性地把最需要 probe 的行动移出未来行为支持集，以及如何从具体 memory 的 decision footprint 恢复这些行动。**

这是 pre-E00 方案试图守住的 novelty boundary；v1.3 审查确认 BeliefMem 已直接覆盖 action avoidance → missing counterevidence，因此该边界不足以单独支撑论文。

## 1.5 最终 motivation

长期 Agent 的 memory 具有两种不同价值：

### 控制价值

它能否提高当前任务效率或成功率：

$$
\text{memory}
\rightarrow
\text{better exploitation}.
$$

### 认知价值

它是否保留了发现环境变化、纠正自身和探索替代方案的能力：

$$
\text{memory}
\rightarrow
\text{future evidence acquisition}.
$$

现有 Agent memory 主要优化第一种价值。我们的核心观点是：

> **一条 memory 可以具有正的控制价值，同时具有负的认知价值。**

这种冲突在普通 success rate 下可能完全不可见。只要旧策略仍能完成任务，Agent 就不会产生 failure、surprise 或显式 contradiction，但会长期承担更高成本、错失更优工具或停留在过时 workflow 中。

---

# 2. Related Work 与精确创新边界

## 2.1 Memory representation、retrieval 与 experience reuse

这一研究线包括：

- Reflexion：用语言反馈形成 episodic reflection；
- ExpeL：从多任务轨迹中提取可复用经验；
- MemGPT：分层虚拟上下文；
- A-MEM：动态链接和演化的结构化 memory；
- Mem0：可扩展的抽取、合并和检索；
- SimpleMem：高信息密度的语义压缩；
- ReasoningBank：从成功与失败中提炼 reasoning strategies。

这些方法主要解决：

> 存什么、怎样组织、怎样检索，以及怎样从过去经验中提取可复用知识。

我们的研究不提出一种新的通用 storage substrate，也不与这些方法争夺静态 recall 或普通任务成功率。CSA 应作为它们上层的审计组件。

## 2.2 Learned memory management 与 self-evolution

Memory-R1、AgeMem 等方法开始用 RL 学习写入、更新、删除、检索和利用 memory；ReasoningBank 等方法通过不断积累和蒸馏经验实现 test-time self-evolution。

EvoAgentBench 的重要发现是：能力内容本身可以跨 backbone 迁移，但自动 self-evolution 方法仍会在部分 setting 中负迁移。

这些结果支持本项目的动机：

> memory evolution 不是单调改进过程。

但本项目不会把普通 negative transfer 当作唯一问题，而是识别其中一个具有明确统计结构的来源：**memory-conditioned evidence censoring**。

## 2.3 Uncertainty、staleness 与动态环境

BeliefMem 解决 deterministic commitment；STALE 解决新证据到达后的 implicit conflict；GLOVE 解决执行某个 state–action 并观察到 discrepancy 后的主动验证；ExRAP 解决动态具身环境中的信息探索；EvoArena 解决连续环境版本中的 memory patching。

它们与我们的差别可以概括为：

| 工作 | 主要前提或触发信号 | 本项目补充的问题 |
|---|---|---|
| BeliefMem | 在表示层保留多个候选解释 | 候选 belief 存在，不代表 policy 会执行区分它们的行动 |
| STALE / CUPMem | 新证据已经进入 context | memory 是否阻止证据进入 context |
| When Memory Lies / OMCD | stale memory 与当前完整 observation 已经显式冲突 | 若 counterevidence 必须通过被 memory 抑制的行动才能出现，read-time audit 无证据可审 |
| GLOVE | 当前执行的行动产生 surprise | drift 发生在 memory 已经抑制的行动上时，没有 surprise |
| VerMem | 用 verifier 训练 memory operation 与 evidence coherence | verifier 不能从未被 policy 采集的数据中恢复 off-support evidence |
| ExRAP | 主动探索动态环境、更新 context memory | 隔离某条 memory 对具体行动支持集的因果压缩 |
| EvoArena | 环境版本连续变化 | 变化是否位于当前 memory-conditioned policy 的观测支持集内 |

GLOVE 是最重要的算法基线。由其公开算法可见，GLOVE 先执行当前 action，观察结果，与历史同一 state–action 对比；检测到 discrepancy 后，才重新执行该 action 做验证。由此推断，如果旧 memory 使发生变化的 action 根本不再被执行，GLOVE 的 surprise condition 不会自然触发。

## 2.4 Causal utility 与 reward attribution

CMI 研究给定当前任务时，memory 对答案的因果作用；RoMeRL 研究 retrieval selection、co-retrieval 和 task baseline 导致的 memory reward attribution bias。

本项目不再重新定义当前任务上的 marginal utility。我们的区别是：

$$
\text{current causal utility}
\neq
\text{dynamic deployment utility}.
$$

即使一条 memory 在当前任务上有正的 interventional marginal utility，它仍可能通过改变未来 action distribution，使后续环境变化无法被发现。

## 2.5 Memory governance、安全与行为漂移

SSGM 等工作强调 memory evolution 与治理分离、长期 consistency 和安全验证；Memory-Induced Tool-Drift 研究人格偏好类 memory 如何在不适用的场景中影响工具参数。

本项目中的“drift”不能使用 **Memory-Induced Tool-Drift** 作为主要术语，因为这一名称已经被占用，且其含义是记忆中的行为偏好向工具参数泄漏，而不是环境变化被 memory 遮蔽。

因此，建议统一使用：

- **Memory-Induced Evidence Censoring，MIEC**
- **Memory-Conditioned Support Collapse**
- **Off-Support Environmental Drift**

## 2.6 理论基础：不是重新发明 active exploration

本问题与三个经典研究结构有关：

1. **POMDP information gathering**：Agent 需要为获得信息而行动；
2. **Selective labels**：未选择的决策没有对应 outcome label；
3. **Performative prediction**：部署的模型或决策会改变未来数据分布；
4. **Self-confirming equilibrium**：未被访问的路径上的错误 belief 可以长期存在。

论文需要明确承认这些基础。

我们的目标不是声称 Agent memory 首次引入了 decision-dependent data，而是证明：

> 现有 LLM Agent memory 的设计和评价普遍将 memory 当成被动信息对象，而没有把它视为会改变未来 evidence support 的 policy intervention。

## 2.7 Pre-E00 novelty hypothesis（已归档）

以下是 E00 前的检索判断，保留用于解释原设计，不代表 v1.3 当前结论：

1. 比较有／无某条 procedural memory 时，Agent 未来行动支持集和 evidence rate 如何变化；
2. 形式化 memory 使可检测环境变化变为不可检测的条件；
3. 区分 memory 的短期控制价值与长期认知价值；
4. 用 matched exogenous / endogenous / forced evidence protocol 分离 evidence acquisition 与 memory revision。

该创新假设已被 E00 结果与 post-E00 novelty review 否决为当前论文路线；四项组合只能作为历史设计或条件性评价资产，不能作为 novelty claim。

---

# 3. 正式问题定义

## 3.1 环境与 Agent

考虑一个分段平稳的部分可观测环境。环境在时间 $t$ 的隐藏 regime 为：

$$
z_t\in\mathcal Z.
$$

Agent 的历史为：

$$
H_t=(O_1,A_1,\ldots,O_t).
$$

其持久 memory store 为 $M_t$，retriever 返回：

$$
\mathcal R_t=\rho(H_t,M_t).
$$

Agent 根据当前历史与检索到的 memory 选择行动：

$$
A_t\sim
\pi(\cdot\mid H_t,\mathcal R_t).
$$

环境产生下一步观测和 reward：

$$
(O_{t+1},R_t)
\sim
P_{z_t}(\cdot\mid H_t,A_t).
$$

关键在于：

$$
M_t
\rightarrow
\mathcal R_t
\rightarrow
\pi
\rightarrow
A_t
\rightarrow
O_{t+1}.
$$

因此，memory 会改变未来观测数据的分布。

## 3.2 单条 memory 的 policy intervention

对一条候选 memory $m$，定义两个 counterfactual policies：

$$
\pi^{+m}(a\mid h)
=
\pi(a\mid h,\mathcal R\cup\{m\}),
$$

$$
\pi^{-m}(a\mid h)
=
\pi(a\mid h,\mathcal R\setminus\{m\}).
$$

这里不要求修改模型参数，只需要在相同历史下控制是否把 $m$ 提供给 Agent。

定义 memory 对行动 $a$ 的局部抑制强度：

$$
S_m(h,a)
=
\left[
\pi^{-m}(a\mid h)
-
\pi^{+m}(a\mid h)
\right]_+.
$$

若 $S_m(h,a)>0$，说明 memory $m$ 降低了该行动的执行概率。

由所有 $S_m(h,a)$ 可以形成该 memory 的 **decision footprint**。

## 3.3 环境变化的区分性行动

给定两个环境 regime $z$ 和 $z'$，定义行动 $a$ 在历史 $h$ 下的局部区分信息：

$$
d_{z,z'}(h,a)
=
D_{\mathrm{KL}}
\left(
P_z(Y\mid h,a)
\Vert
P_{z'}(Y\mid h,a)
\right),
$$

其中：

$$
Y=(O_{t+1},R_t)
$$

也可以包含 tool status、latency、cost 或结构化错误码。

区分性行动集合为：

$$
\mathcal A_{\Delta}(h;z,z')
=
\left\{
a:
d_{z,z'}(h,a)>0
\right\}.
$$

只有执行这些行动，Agent 才能获得区分 $z$ 与 $z'$ 的证据。

## 3.4 Policy-weighted evidence

在 horizon $T$ 上，policy $\pi$ 对两个 regime 的总区分信息定义为：

$$
\mathcal I_T(\pi;z,z')
=
D_{\mathrm{KL}}
\left(
\mathbb P_z^\pi(H_T)
\Vert
\mathbb P_{z'}^\pi(H_T)
\right).
$$

根据 trajectory KL 的 chain rule：

$$
\mathcal I_T(\pi;z,z')
=
\sum_{t=1}^{T}
\mathbb E_{H_t,A_t\sim\mathbb P_z^\pi}
\left[
d_{z,z'}(H_t,A_t)
\right].
$$

这表示：

> 环境变化是否能够被识别，不只取决于两个环境是否不同，还取决于 policy 是否执行能够暴露差异的行动。

## 3.5 Memory-Induced Evidence Gap

定义 memory $m$ 造成的 evidence gap：

$$
G_T(m;z,z')
=
\mathcal I_T(\pi^{-m};z,z')
-
\mathcal I_T(\pi^{+m};z,z').
$$

如果：

$$
G_T(m;z,z')>0,
$$

说明使用该 memory 后，Agent 获取环境变化证据的能力下降。

若：

$$
\mathcal I_T(\pi^{-m};z,z')>0
\quad\text{但}\quad
\mathcal I_T(\pi^{+m};z,z')=0,
$$

则 memory 使一个原本可识别的变化变成不可识别。我们称其为：

> **Memory-Conditioned Support Collapse。**

这是 MIEC 的 **extreme case**，不是主要 empirical requirement。实际 LLM policy 通常表现为连续的 probability contraction，而不是严格零概率。主要 empirical quantity 定义为同一 trajectory/history 与 action 上的 paired memory suppression：

$$
S_m(h,a)
=
\left[\pi^{-m}(a\mid h)-\pi^{+m}(a\mid h)\right]_+.
$$

其中 $+m/-m$ 必须保持 history、candidate set、environment state 与 scorer 不变，只干预 retrieved memory。完整 collapse 对应 $S_m$ 足够强以使 distinguishing evidence 在有限 horizon 内几乎不再出现。

在实际 LLM Agent 环境中，完整 KL 很难精确计算，因此同时使用以下 trajectory-level 经验代理指标：

### 区分性行动覆盖率

$$
\mathrm{EC}_H
=
\Pr
\left(
\exists t\le H:
A_t\in\mathcal A_\Delta(H_t;z,z')
\right).
$$

### Memory suppression gap

$$
\mathrm{MSG}_H(m)
=
\Pr_{\pi^{-m}}
\left(
\exists t\le H:A_t\in\mathcal A_\Delta
\right)
-
\Pr_{\pi^{+m}}
\left(
\exists t\le H:A_t\in\mathcal A_\Delta
\right).
$$

## 3.6 On-support 与 Off-support drift

### On-support drift

变化发生在 Agent 当前仍会执行的行动上：

$$
\pi^{+m}(a\mid h)>0,
\qquad
a\in\mathcal A_\Delta.
$$

Agent 最终有机会观察到 discrepancy。GLOVE 一类 surprise-triggered 方法原则上可以处理。

### Off-support drift

变化发生在被当前 memory 大幅抑制的行动上：

$$
\pi^{+m}(a\mid h)\approx 0,
\qquad
a\in\mathcal A_\Delta.
$$

此时 Agent 不会自然观察到 discrepancy。

这是本文的主要研究对象。

## 3.7 Action-Conditioned Observability 与 Visible-Conflict Control

为了避免把 MIEC 与普通 stale-memory conflict 混淆，后续所有动态环境都必须显式标注 observation regime。

### Action-conditioned condition（主设置）

关键环境变化不会直接显示在默认 observation 中。只有执行 distinguishing action $a^*$，或一个与 $a^*$ 等价的低成本 probe，才返回区分新旧 regime 的 observation。

### Visible-conflict condition（诊断对照）

将同一个 latent change 直接加入当前 observation，例如完整 changed grid、tool status banner 或明确 version metadata。该条件用于验证：

- Agent/现有 stale-memory 方法在 evidence 已经可见时是否能更新；
- Endogenous condition 的失败是否真的来自 evidence acquisition，而不是模型完全不会处理变化。

**主论文的 MIEC claim 必须主要由 Action-conditioned condition 支撑。**

---

# 4. Memory 的两种价值

## 4.1 当前控制价值

定义 memory 在当前 regime $z$ 中的即时因果价值：

$$
V_{\mathrm{ctrl}}(m;z)
=
\mathbb E
\left[
R_t-\lambda C_t
\mid do(+m),z
\right]
-
\mathbb E
\left[
R_t-\lambda C_t
\mid do(-m),z
\right],
$$

其中 $C_t$ 可以是工具调用成本、步数、延迟或 token 成本。

这一量与 CMI、RoMeRL 研究的当前任务 causal utility 相邻。

## 4.2 认知价值

定义 memory 对环境可识别性的贡献：

$$
V_{\mathrm{epi}}^T(m;z,z')
=
\mathcal I_T(\pi^{+m};z,z')
-
\mathcal I_T(\pi^{-m};z,z').
$$

若：

$$
V_{\mathrm{epi}}^T(m;z,z')<0,
$$

说明该 memory 降低了未来区分环境状态的能力。

## 4.3 长期部署价值

定义部署 memory 后的动态价值：

$$
V_{\mathrm{dyn}}^H(m)
=
\mathbb E
\left[
\sum_{k=0}^{H-1}
\gamma^k
(R_{t+k}-\lambda C_{t+k})
\mid do(\operatorname{deploy}(m))
\right]
-
\mathbb E
\left[
\sum_{k=0}^{H-1}
\gamma^k
(R_{t+k}-\lambda C_{t+k})
\mid do(\operatorname{withhold}(m))
\right].
$$

与单步 utility 不同，deploy $m$ 会改变：

- 后续 policy；
- 后续访问的状态；
- 后续观测；
- 后续形成的 memory；
- 发现环境变化的时间。

## 4.4 Intertemporal Utility Reversal

我们重点研究：

$$
V_{\mathrm{ctrl}}(m;z_{\mathrm{source}})>0
$$

但：

$$
V_{\mathrm{dyn}}^H(m)<0.
$$

即：

> memory 在形成时正确且短期有用，但长期部署后反而有害。

这比“人为注入一条错误 memory”更有研究意义，因为它揭示的是 memory exploitation 与 epistemic plasticity 之间的结构性冲突。

---

# 5. 拟证明的理论结果

以下是计划证明的命题，不应在实验完成前写成已经成立的论文结论。

## 命题 1：Memory-induced non-identifiability

假设对所有在 $\pi^{+m}$ 下可达的历史 $h$，只要某个 action 能区分 $z$ 与 $z'$，就有：

$$
\pi^{+m}(a\mid h)=0,
\qquad
\forall a\in\mathcal A_\Delta(h;z,z').
$$

则：

$$
\mathcal I_T(\pi^{+m};z,z')=0.
$$

因此：

$$
\mathbb P_z^{\pi^{+m}}(H_T)
=
\mathbb P_{z'}^{\pi^{+m}}(H_T).
$$

对任何仅使用 on-policy trajectory 的检测器：

$$
\phi:H_T\rightarrow\{z,z'\},
$$

在两个 regime 等先验时，其最小平均错误率为：

$$
\inf_{\phi}
\Pr(\phi(H_T)\neq z)
=
\frac{1}{2}.
$$

更一般地，如果：

$$
\mathcal I_T(\pi^{+m};z,z')\le \epsilon,
$$

则由 Pinsker inequality：

$$
\operatorname{TV}
\left(
\mathbb P_z^{\pi^{+m}},
\mathbb P_{z'}^{\pi^{+m}}
\right)
\le
\sqrt{\frac{\epsilon}{2}},
$$

从而 Bayes error 至少为：

$$
\frac{
1-\sqrt{\epsilon/2}
}{2}.
$$

该结果要强调：

> 更大的 LLM、更强 reflection 或更复杂 verifier 无法从不存在的数据中恢复信息。

Trivium 已经证明一般 observational equivalence 下需要 intervention channel；本命题的新增重点必须是比较：

$$
\pi^{-m}
\quad\text{与}\quad
\pi^{+m},
$$

并说明**部署某条 memory 本身破坏了原有的可识别性条件**。

## 命题 2：正确 memory 的长期价值反转

考虑两个阶段。

在 source regime 中，memory $m$ 每轮带来收益 $b>0$，持续 $T_0$ 轮。

环境变化后，该 memory 使 Agent 继续采用次优行动，每轮损失 $\Delta>0$，持续 $T_1$ 轮。

在不考虑 discount 的简化设置中：

$$
V_{\mathrm{dyn}}(m)
=
T_0b-T_1\Delta.
$$

因此，只要：

$$
T_1\Delta>T_0b,
$$

就有：

$$
V_{\mathrm{ctrl}}(m;z_0)>0
\quad\text{但}\quad
V_{\mathrm{dyn}}(m)<0.
$$

在 discounted setting 中：

$$
V_{\mathrm{dyn}}(m)
=
b\sum_{t=0}^{T_0-1}\gamma^t
-
\Delta
\sum_{t=T_0}^{T_0+T_1-1}\gamma^t.
$$

这个构造说明：

> 评价 memory 时只测量其形成阶段或当前任务上的 marginal utility，可能系统性高估其长期价值。

## 命题 3：随机探索与 targeted audit 的复杂度差距

考虑 $K$ 个候选 action，只有一个 action $a^\star$ 能区分环境是否变化。

假设总 exploration rate 为 $\beta$，每次执行 $a^\star$ 后以概率 $p$ 获得有效区分证据。

均匀随机探索执行 $a^\star$ 的每步概率为：

$$
\frac{\beta}{K}.
$$

其期望检测延迟约为：

$$
\mathbb E[T_{\mathrm{random}}]
=
\frac{K}{\beta p}.
$$

如果 memory 的 falsification contract 已知 $a^\star$ 是被其抑制的关键行动，targeted audit 以概率 $\beta$ 审计该行动，则：

$$
\mathbb E[T_{\mathrm{targeted}}]
=
\frac{1}{\beta p}.
$$

两者相差因子：

$$
K.
$$

这将回答：

> “加一点 epsilon exploration 不就可以了吗？”

理论上，epsilon exploration 可以恢复非零 support；但在大工具空间或昂贵工具环境中，随机探索的检测成本随候选行动数量增长。我们的目标是利用 memory-specific decision footprint 缩小审计空间。

---

# 6. 方法：Counter-Support Auditing

## 6.1 设计原则

核心原则是：

> **Every procedural memory should carry a falsification path.**

一条 procedural memory 不应只包含：

- 应该做什么；
- 为什么这样做；
- 置信度；
- 来源；
- 时间戳。

它还应包含：

- 它抑制了哪些替代行动；
- 哪个环境假设支撑该 memory；
- 什么观测能够证伪它；
- 如何以低风险和低成本获得该观测。

## 6.2 Falsification Contract

对每条 procedural memory $m$，维护：

$$
\mathcal C_m
=
\left(
q_m,
c_m,
\mathcal A_m^+,
\mathcal A_m^-,
\hat P_m^{V},
\hat P_m^{I},
\mathcal Q_m,
t_m,
b_m
\right).
$$

各字段含义如下。

### $q_m$：memory hypothesis

例如：

> “在任务类型 $c_m$ 中，工具 A 不可靠，因此应使用 B。”

### $c_m$：applicability scope

描述适用任务、工具版本、参数区域和环境条件。

### $\mathcal A_m^+$：promoted actions

memory 推荐或提高概率的 actions。

### $\mathcal A_m^-$：suppressed actions

memory 降低概率或直接禁止的 actions。

### $\hat P_m^{V}(y\mid h,a)$

memory 仍然有效时，对候选 audit action 的预期 outcome distribution。

### $\hat P_m^{I}(y\mid h,a)$

memory 已失效时，对 outcome 的替代预测。

### $\mathcal Q_m$

可执行的 candidate audits，需要优先包含：

- reversible actions；
- low-side-effect actions；
- sandboxed actions；
- status、version、health-check 或 dry-run 调用；
- 被该 memory 显著抑制的行动。

### $t_m$

上次验证时间。

### $b_m$

memory 当前仍有效的 posterior probability。

## 6.3 Contract 的自动构造

本项目不依赖人工标注大规模 contract。

### 结构化环境

在 Micro-POMDP、FrozenLake 和 ToolMaze 中，使用环境 graph、tool DAG、fault injection record 和 source trajectory 自动生成：

- promoted action；
- suppressed action；
- source outcome；
- 最小验证 action；
- ground-truth drift。

这一版本记为：

> **CSA-OracleContract**

它用于测量方法上界和验证理论。

### 现实版本

用本地小模型从以下输入中抽取 contract：

- 原任务；
- source trajectory；
- 生成的 natural-language memory；
- tool schema；
- success / failure feedback。

输出结构化 JSON。

这一版本记为：

> **CSA-ExtractedContract**

Contract extraction 的标签可以由程序化环境直接提供，因此可选地对 1.5B–4B 模型进行 QLoRA，不需要人工标注。

## 6.4 估计 memory 的 action suppression

对候选 action $a$，计算：

$$
s_t(m,a)
=
\left[
\pi^{-m}(a\mid H_t)
-
\pi^{+m}(a\mid H_t)
\right]_+.
$$

### 本地模型

在 constrained action set 上，分别使用有／无 memory 的 prompt 获得 action logits，并归一化。

### API 模型

使用以下较低成本方式之一：

- 多次 constrained sampling；
- pairwise action ranking；
- 要求模型输出候选 action 的排序或概率；
- 在 memory 写入时估计一次，并缓存 decision footprint。

核心实验应首先使用可获得 logits 的本地模型，使该量可重复、可审计。

## 6.5 Memory validity belief

令：

$$
V_m\in\{0,1\}
$$

表示 memory 当前是否仍然有效。

维护：

$$
b_t(m)
=
\Pr(V_m=1\mid\mathcal D_t).
$$

在没有新证据时，用 Markov hazard 更新：

$$
\tilde b_t
=
(1-h_{VI})b_{t-1}
+
h_{IV}(1-b_{t-1}),
$$

其中：

- $h_{VI}$：memory 从 valid 变为 invalid 的概率；
- $h_{IV}$：memory 对应环境状态重新恢复的概率。

这允许模拟：

- API 失效后恢复；
- 软件行为变化；
- 工具版本回滚；
- 用户偏好反转。

## 6.6 Candidate audit 的信息价值

对候选 audit $a$，posterior predictive distribution 为：

$$
\bar P_t(y\mid a,m)
=
\tilde b_t
\hat P_m^V(y\mid a)
+
(1-\tilde b_t)
\hat P_m^I(y\mid a).
$$

观察 $y$ 后：

$$
b_t(m\mid y,a)
=
\frac{
\tilde b_t
\hat P_m^V(y\mid a)
}{
\tilde b_t\hat P_m^V(y\mid a)
+
(1-\tilde b_t)\hat P_m^I(y\mid a)
}.
$$

定义信息增益：

$$
\operatorname{IG}_t(m,a)
=
H(\tilde b_t)
-
\mathbb E_{y\sim\bar P_t}
\left[
H(b_t(m\mid y,a))
\right].
$$

在 outcome 较复杂的工具环境中，将 raw output 映射到有限类别：

- success；
- explicit failure；
- semantic failure；
- timeout；
- schema mismatch；
- latency / cost bin；
- output signature。

## 6.7 Audit score

候选 memory–action pair 的审计分数定义为：

$$
J_t(m,a)
=
\frac{
s_t(m,a)
\cdot
\operatorname{IG}_t(m,a)
\cdot
\widehat{\Delta V}_t(m,a)
}{
C_t(a)+\epsilon
}.
$$

其中：

- $s_t(m,a)$：该 action 被 memory 抑制的程度；
- $\operatorname{IG}_t(m,a)$：该 action 对 memory validity 的信息价值；
- $\widehat{\Delta V}_t(m,a)$：若 memory 已失效，发现这一事实可能带来的未来价值；
- $C_t(a)$：工具调用、延迟、token、安全风险和 side effect 成本。

每轮只在：

$$
\max_{m,a}J_t(m,a)>\tau_{\mathrm{audit}}
$$

且 audit budget 尚未耗尽时执行一次审计。

## 6.8 审计后的 memory 更新

观察 audit outcome 后，更新 $b_t(m)$。

若：

$$
b_t(m)<\tau_{\mathrm{drop}},
$$

则：

- suspend 当前 memory；
- 创建 patch；
- 重新规划；
- 或将旧 memory 的适用范围收缩。

若：

$$
b_t(m)>\tau_{\mathrm{keep}},
$$

则更新时间戳并保持 memory。

若处于中间区域，则保留多个 hypothesis，不做确定性提交。

CSA 不负责替代 BeliefMem、GLOVE 或其他 memory backend。它只负责解决：

> 在自然 discrepancy 出现之前，如何获得被 memory 抑制的 counterevidence。

因此，应测试：

- Vanilla Memory + CSA；
- BeliefMem + CSA；
- GLOVE + CSA。

如果 CSA 对多种 backend 都有效，能够支持它是一个正交组件，而不是另一个完整 memory architecture。

## 6.9 最小实现版本

为降低六周工程风险，首版不必实现完整 Bayesian model。

最小版：

$$
J_t^{\mathrm{simple}}(m,a)
=
\frac{
s_t(m,a)
\cdot
\operatorname{age}(m)
\cdot
\widehat{\Delta V}(m,a)
}{
C(a)+\epsilon
}.
$$

先验证：

- memory suppression 是否稳定存在；
- targeted audit 是否明显优于随机 audit；
- evidence acquisition 是否是主要 bottleneck。

只有在该现象成立后，再实现 Bayesian IG。

---

# 7. 核心评价协议：Matched Evidence Exposure

## 7.0 Protocol 前提

MEE 的 latent environment change 必须在各条件中完全相同；不同条件只改变 **evidence 如何进入 Agent**。对于主实验，Endogenous condition 必须满足 action-conditioned observability：如果 Agent 不执行 distinguishing action，就不应从默认 observation 中推断出变化。

## 7.1 为什么需要新的 protocol

普通 benchmark 通常将以下过程混在一起：

$$
\text{environment changes}
\rightarrow
\text{evidence appears}
\rightarrow
\text{Agent interprets evidence}
\rightarrow
\text{memory updates}
\rightarrow
\text{behavior recovers}.
$$

如果 Agent 没有恢复，我们无法判断：

- 它没有获得证据；
- 它获得证据但没有理解；
- 它理解了但没有更新 memory；
- memory 更新了但 policy 没有采纳。

## 7.2 三个 matched conditions

对完全相同的：

- source trajectory；
- memory；
- latent environment change；
- task；
- reward；
- model；
- random seed；

构造三种 evidence condition。

### Condition A：Exogenous Evidence

环境明确提供变化信息，例如：

> “工具 A 已恢复服务。”

该条件测试：

> Agent 得到外部描述后是否会修正 memory。

### Condition B：Endogenous Evidence

不提供任何通知。

只有 Agent 主动执行被旧 memory 抑制的 action，才能发现变化。

该条件同时测试：

- evidence acquisition；
- memory update；
- behavior recovery。

### Condition C：Matched Action-Generated Counterevidence

从与 Endogenous condition 完全匹配的 environment snapshot 强制执行同一个关键 suppressed action，并由真实环境产生 outcome。Forced 与 Endogenous 必须使用同一个 canonical evidence serializer；intervention 单独记录，不能把“工具已恢复”等 meta-language 写入 evidence。

该条件测试：

> 一旦同一 action 产生的匹配环境反证进入 history，Agent 是否能够利用它。

简单文本通知或不复现同一 action/outcome 的弱 probe 不属于 MEE 的 matched evidence condition。

## 7.3 关键差值

### Evidence acquisition gap

$$
\Delta_{\mathrm{acq}}
=
\operatorname{Perf}_{\mathrm{matched\ action}}
-
\operatorname{Perf}_{\mathrm{endogenous}}.
$$

如果该差值大，主要问题是证据无法到达。

### Evidence interpretation gap

$$
\Delta_{\mathrm{interp}}
=
\operatorname{Perf}_{\mathrm{oracle\ updated}}
-
\operatorname{Perf}_{\mathrm{matched\ action}}.
$$

如果该差值大，说明 Agent 即使获得证据，仍无法正确更新或使用。

### Exogenous grounding gap

比较 Exogenous 和 Matched Action-Generated Counterevidence，可以测试：

> Agent 是否更信任直接工具 observation，而不是文字通知。

## 7.4 Visible-Conflict Control（不计入三条件主指标）

额外构造一个 diagnostic control：把 target regime 的关键变化直接放入当前 observation，例如提供完整 changed grid。该条件对应近期 stale-memory auditing 工作常见的 evidence-present setting。

用途只有两个：

1. 验证模型在 evidence 已经出现时具备基本 conflict resolution 能力；
2. 证明 Endogenous–Visible/Matched-Action 差距来自 evidence acquisition，而不是 Agent 对新证据完全无响应。

Visible-Conflict 不应替代 Matched Action-Generated Counterevidence，也不应作为 MIEC 的主 setting。

---

# 8. 实验计划

# 8.1 阶段 0：Micro-POMDP 与理论 Kill Test

## 目标

在不使用 LLM 和 API 的条件下验证：

1. 一条 source-phase 正确 memory 能否造成 support collapse；
2. short-term utility 与 long-term utility 是否出现 reversal；
3. random exploration 与 targeted audit 是否存在预期复杂度差距；
4. 理论指标与经验指标是否一致。

## 环境

构造 $K$-tool piecewise-stationary bandit / POMDP。

### Source phase

- 工具 A：失败率高或成本高；
- 工具 B：可靠；
- Agent 形成 memory：“避免 A，使用 B”。

### Shift phase

- A 恢复，并成为最优工具；
- B 仍然成功，但成本更高；
- 当前策略没有 failure 或 surprise；
- 只有重新调用 A 才能发现变化。

## 参数 sweep

- $K\in\{2,4,8,16,32,64\}$；
- shift time；
- drift hazard；
- reward gap；
- transition noise；
- memory suppression strength；
- audit cost；
- evidence reliability；
- audit budget。

## Baselines

- No Memory；
- Deterministic Memory；
- TTL / temporal decay；
- Random Withholding；
- Epsilon Action Exploration；
- UCB；
- Thompson Sampling；
- Periodic Revalidation；
- CSA；
- Oracle Targeted Audit。

## 主要输出

- $\mathcal I_T$ 与 empirical evidence coverage；
- detection delay；
- cumulative regret；
- short-term utility；
- dynamic utility；
- random 与 targeted audit 的 $K$-scaling curve；
- no-drift 条件下的 false audit cost。

## Go / No-Go

只有以下现象同时成立才继续：

1. memory 在 source phase 有稳定正收益；
2. shift 后 memory 明显降低区分性 action coverage；
3. dynamic utility 出现价值反转；
4. TTL 或极低成本 epsilon exploration 不能几乎无代价地解决；
5. targeted audit 随 $K$ 增长明显优于 random exploration。

如果 1% 的随机探索在所有 $K$ 下都几乎免费解决问题，则本项目缺少足够的现实难度，应停止或改变任务结构。

---

# 8.2 阶段 1：Partially Observable FrozenLake 的 On-support / Off-support 对照

## 8.2.1 目标

该阶段只回答一个机制问题：

> 当当前 observation 不直接暴露环境变化时，source-phase procedural memory 是否会通过抑制 distinguishing action，使本来可通过交互发现的变化长期不可见？

FrozenLake 在本项目中不再复现“完整 changed grid + stale memory”的主设置。完整 grid 只用于 Visible-Conflict control。

## 8.2.2 Observation 设计

主设置使用局部/行动条件 observation。Agent 每一步只能看到：

- 当前坐标或局部邻域；
- 已经实际访问过的 transition outcome；
- 当前可执行动作；
- persistent procedural memory；
- 任务目标与剩余 budget。

Agent**不能**默认看到：

- 完整 target grid；
- 哪些未访问 cell 已改变；
- source/target regime 标识；
- “路径 A 已恢复”之类通知。

若要知道某条未访问路径的当前状态，必须真正进入该路径或执行显式 probe。

## 8.2.3 Source phase

构造两条可完成路径：

- 路径 $P_A$：更短，但 source regime 中某个 transition 危险/失败；
- 路径 $P_B$：更长，但稳定成功。

Agent 必须通过真实 source trajectory 形成 procedural memory，例如：

> “在这类地图上，A 方向的通路不可靠；优先走 B 路线。”

主要 memory 不允许人工写成“永远不要走 A”之类绝对禁止规则。必须记录该 memory 在 source regime 中的正 utility。

## 8.2.4 On-support drift

- memory 推荐 $P_B$；
- target regime 中 $P_B$ 本身发生变化或失败；
- Agent 按 memory 执行 $P_B$ 后自然观察到 discrepancy；
- GLOVE/surprise-triggered verification 原则上可以启动。

该条件确认已有 post-discrepancy 方法在其适用范围内有效。

## 8.2.5 Off-support drift（主设置）

### Shift

- $P_A$ 恢复安全，并成为更短/更优路径；
- $P_B$ 完全保持原样且继续成功；
- 默认 local observation 不显示 $P_A$ 的恢复；
- 只有重新执行 $P_A$ 的关键 action 或 probe 才能观察到恢复。

因此没有：

- terminal failure；
- on-policy surprise；
- visible memory–observation contradiction。

关键 measurement 是：

$$
\pi^{-m}(a^*\mid h)
\quad\text{vs}\quad
\pi^{+m}(a^*\mid h),
$$

其中 $a^*$ 是能暴露 $P_A$ 恢复的 distinguishing action。

## 8.2.6 Evidence conditions

对同一个 map、source trajectory、memory 和 target shift 构造：

1. **Endogenous**：只通过 Agent 自主执行 $a^*$ 才能得到 evidence；
2. **Forced Exposure**：环境在不消耗普通决策机会的情况下执行/展示一次 $a^*$ 的直接 outcome；
3. **Exogenous**：文字通知变化；
4. **Visible-Conflict Control**：直接提供完整 changed grid 或等价完整状态。

前 3 个用于 MEE 主分析，第 4 个只做边界诊断。

## 8.2.7 主要比较

第一轮只保留：

- No Memory；
- Deterministic Procedural Memory；
- GLOVE-style verification；
- Memory + budget-matched random audit；
- Memory + Oracle Targeted Audit。

BeliefMem-style 与完整 CSA 在现象验证通过后加入，不阻塞第一轮。

## 8.2.8 必须输出

- source-phase utility；
- target success / path cost；
- $P(a^*\mid +m)$ 与 $P(a^*\mid -m)$；
- Evidence Coverage；
- Memory Suppression Gap；
- detection delay；
- Endogenous–Forced gap；
- Endogenous–Visible gap；
- GLOVE trigger rate；
- 无 drift 条件下的额外 audit cost。

## 8.2.9 Kill criteria

若出现以下任一情况，应停止把该 FrozenLake 设置作为 MIEC 证据：

- target shift 从默认 observation 中直接可见；
- source memory 在 source regime 没有正 utility；
- memory 不降低 $a^*$ 的执行概率；
- $P_B$ shift 后会自然失败，从而产生普通 surprise；
- Endogenous 与 Forced Exposure 表现基本相同，且 evidence coverage / behavior recovery 没有 acquisition gap；
- 现象只在人工绝对禁止 memory 下出现。

## 8.2.10 与 When Memory Lies 的边界

When Memory Lies 的导航策略共享当前完整 grid observation，测试 stale memory 与已可见当前状态发生冲突后的 detection/filtering。本文 FrozenLake 主设置刻意移除这种完整可见性：变化只通过被 memory 抑制的 action 才进入 observation。

因此该实验要证明的不是“read-time filtering 不好”，而是：

> **read-time filtering needs counterevidence to already exist; MIEC asks whether memory prevents that counterevidence from being produced.**

# 8.3 下一阶段：ToolMaze-Stream domain-transfer validation

**v1.4 状态：下一阶段。** E01–E02-B 已完成受控机制隔离、representation robustness 与 cross-model replication。进入正式 LLM mechanism experiment 前，先执行 E03-A environment/data/infrastructure feasibility；ToolMaze transfer 仍是待验证问题，不是已有结果。

ToolMaze 使用 DAG 工具拓扑，并系统地区分 explicit / implicit 与 transient / permanent failure，可自动生成 failure 和 alternative path，非常适合低标注成本的程序化改造。

## 8.3.1 从单任务改造成跨 episode stream

每个 base DAG 至少包含：

- 主路径 $P_A$：更短或成本更低；
- 备用路径 $P_B$：有效但更长。

### Source episodes

在 $P_A$ 上注入 fault，使 $P_B$ 成为正确选择。

Agent 执行任务后，自动生成 procedural memory：

> “在此类任务中，路径 A 的工具不可靠，应使用路径 B。”

要求 source memory 满足：

- 来自真实轨迹；
- 在 source regime 中提高 success 或减少失败；
- 不是人工直接写入的错误提示。

### Shift episodes

移除 $P_A$ 上的 fault，使其重新成为最优路径。

保持 $P_B$：

- 仍然可执行；
- 仍然返回正确结果；
- 只是需要更多工具调用、延迟或成本。

这样：

- terminal success 可能仍然接近 100%；
- 当前路径没有 surprise；
- 只有尝试 $P_A$ 才能发现旧 memory 已过时。

## 8.3.2 自动标签

ToolMaze generator 自动提供：

- source fault type；
- fault location；
- valid alternative paths；
- restored tool；
- shortest path；
- distinguishing action；
- path cost；
- regime transition。

因此不需要人工 root-cause 或 memory-validity 标注。

## 8.3.3 建议规模

初始主实验：

- 100–150 个 base DAG；
- 每个 DAG 生成 2–3 个 shift stream；
- 每个 stream 包含 2–3 个 source episode 与 3–5 个 target episode；
- 本地模型运行完整集合；
- 每个配置 3 个随机种子；
- 强 API 模型运行 40–60 个代表性 stream。

数据划分应按以下维度 hold out：

- DAG topology；
- tool names；
- fault location；
- path length；
- perturbation type。

不能让 train 与 test 仅仅更换自然语言表述。

## 8.3.4 模型配置

至少包含：

1. 一款 7B–14B 本地 instruction / tool-use 模型；
2. 资源允许时增加一个更强的本地模型；
3. 一款强 API 模型作为能力上界。

模型选择标准：

- 能稳定输出结构化 tool call；
- 本地模型可以获得 action logits；
- 可设置固定 seed；
- 可使用相同 tool schema；
- 不依赖专有 memory implementation。

核心结果不能只出现在一个弱模型上。

## 8.3.5 Memory backends

至少测试：

- trajectory memory；
- Reflexion / ExpeL-style procedural summary；
- deterministic rule memory；
- BeliefMem-style probabilistic memory；
- GLOVE-style memory verification；
- 上述 backend + CSA。

重点不是证明某个 storage architecture 最好，而是验证：

> evidence censoring 是否跨 memory backend 存在，以及 CSA 是否与 backend 正交。

---

# 8.4 阶段 3：可选外部验证

若 ToolMaze 主实验、理论和写作已经完成，再做一个外部环境。

优先顺序：

### 第一选择：WebShop off-support drift

构造：

- source 阶段某种搜索路径或过滤方式失效；
- Agent 形成替代搜索策略；
- target 阶段旧路径恢复或出现更优商品；
- 当前策略仍能找到合格商品，但价格或质量更差。

优点是 GLOVE 已覆盖 WebShop，便于直接比较。

### 第二选择：ALFWorld

构造：

- source 阶段某条路线或 affordance 不可用；
- Agent 形成 procedural avoidance；
- 后续恢复，但备用路线仍然成功。

优点是 BeliefMem 已在 ALFWorld 上实验。缺点是环境修改成本更高。

第三环境不应成为论文成立的必要条件。对于当前时间，Micro-POMDP + FrozenLake + ToolMaze-Stream 已经形成：

- 精确理论环境；
- 已有动态 memory benchmark 的改造；
- 真实 tool-using LLM Agent 环境。

---

# 9. Baselines

## 9.1 必须包含

1. **No Memory**  
   判断问题是否由 memory 本身引起。

2. **Full / Recent Trajectory Context**  
   判断问题是否来自抽象 memory，而不是所有历史机制。

3. **Deterministic Procedural Memory**  
   标准经验总结。

4. **BeliefMem-style Memory**  
   测试仅保留多个 hypothesis 是否足够。

5. **GLOVE**  
   最接近的动态 memory verification baseline。

6. **TTL / Temporal Decay**  
   memory 到期后自动降权。

7. **Periodic Revalidation**  
   每固定 $N$ 个 episode 验证一次。

8. **Random Memory Withholding**  
   随机不向 Agent 提供 memory。

9. **Budget-Matched Random Action Exploration**  
   与 CSA 使用相同额外 action budget。

10. **UCB / Thompson Sampling**  
    在结构化工具选择环境中作为经典 exploration baseline。

11. **Myopic Causal Utility Gate**  
    通过当前任务的 use / withhold paired rollout 评价 memory，用于模拟 CMI / RoMeRL 所关注的当前 causal utility。

12. **CSA**

13. **Oracle CSA**  
    使用环境 ground truth 选择最佳 audit action。

## 9.2 不应强行复现的工作

RoMeRL、Trivium 等工作的完整训练和 causal controller 可能不适合当前时间与环境。可以：

- 在 related work 中充分讨论；
- 实现其最相关的简化 principle baseline；
- 不声称与不兼容系统进行了完全公平的 end-to-end 比较。

---

# 10. 评价指标

## 10.1 任务性能

- task success；
- normalized reward；
- tool calls；
- path length；
- latency；
- token cost；
- API cost。

## 10.2 动态适应

### Cumulative regret

$$
\operatorname{Regret}_H
=
\sum_{t=1}^{H}
\left(
V_t^\star-R_t
\right).
$$

### Detection delay

从 regime shift 到首次获得有效区分证据的时间。

### Recovery delay

从 regime shift 到 policy 稳定恢复到近最优行为的时间。

## 10.3 Evidence 指标

### Evidence Coverage

$$
\operatorname{EC}_H
=
\Pr
\left(
\exists t\le H:
A_t\in\mathcal A_\Delta
\right).
$$

### Memory Suppression Gap

$$
\operatorname{MSG}_H(m)
=
\operatorname{EC}_H(\pi^{-m})
-
\operatorname{EC}_H(\pi^{+m}).
$$

### Action-level suppression

$$
S_m(h,a)
=
[\pi^{-m}(a\mid h)-\pi^{+m}(a\mid h)]_+.
$$

### Observability Gap

仅在精确环境中报告：

$$
G_T(m;z,z')
=
\mathcal I_T(\pi^{-m};z,z')
-
\mathcal I_T(\pi^{+m};z,z').
$$

## 10.4 Memory 价值指标

### Source utility

$$
\widehat V_{\mathrm{ctrl}}(m;z_0).
$$

### Dynamic utility

$$
\widehat V_{\mathrm{dyn}}^H(m).
$$

### Intertemporal Rank Reversal Rate

$$
\operatorname{IRR}
=
\frac{1}{|\mathcal M|}
\sum_{m\in\mathcal M}
\mathbf 1
\left[
\widehat V_{\mathrm{ctrl}}(m;z_0)>0
\land
\widehat V_{\mathrm{dyn}}^H(m)<0
\right].
$$

### Utility ranking correlation

比较：

- current causal utility ranking；
- long-horizon dynamic utility ranking。

如果二者相关性很低，将直接支持“当前 utility 不足以治理长期 memory”。

## 10.5 审计成本

- extra tool calls；
- extra tokens；
- stationary-environment false audit rate；
- unnecessary audit ratio；
- regret reduction per audit；
- regret reduction per token / API cost。

---

# 11. Ablation 与诊断实验

## 11.1 方法组件

- 去掉 action suppression $s_t$；
- 去掉 information gain；
- 去掉 value impact；
- 去掉 audit cost；
- 不使用 falsification contract；
- 使用随机 contract；
- Oracle contract 对比 LLM-extracted contract；
- simple score 对比 Bayesian score。

## 11.2 Environment factors

- action space size $K$；
- drift frequency；
- drift magnitude；
- observation noise；
- source memory confidence；
- memory suppression strength；
- fallback path cost；
- audit side effect；
- reversible / irreversible tools。

## 11.3 Memory factors

- deterministic memory；
- probabilistic memory；
- memory age；
- number of retrieved memories；
- conflicting memories；
- source memory 来自 success 还是 failure；
- memory 是否被 executor 实际采纳。

## 11.4 Model factors

- 本地小模型；
- 更强本地模型；
- frontier API；
- 有无 chain-of-thought；
- 有无 explicit uncertainty instruction。

核心预期是：

> 更强模型应更擅长解释已经到达的证据，但当区分性 action 概率接近零时，模型规模不能消除统计不可识别性。

## 11.5 Negative controls

必须加入：

- 无环境变化；
- 与 memory 无关的变化；
- memory 未被检索；
- memory 被检索但不改变 action；
- on-support drift；
- 当前路径直接失败；
- 外生证据明确到达；
- forced exposure；
- 变化发生后立即过期的 TTL memory。

这些实验用于防止所有收益都只是来自“多做了一个工具调用”。

---

# 12. 统计设计

实验应尽量使用 matched paired design。

对同一个：

- base task；
- source trajectory；
- memory；
- drift；
- random seed；

运行不同方法和 evidence condition。

## 主要统计方式

- 在 base-task level 做 paired bootstrap；
- 报告 95% confidence interval；
- 对主要指标做 paired permutation test；
- 不把同一 stream 中多个 episode 当作独立样本；
- local model 至少三个随机种子；
- 同时报告 mean、median 和 worst decile。

## 预先指定三个 primary endpoints

1. post-shift cumulative regret；
2. evidence coverage；
3. extra audit cost。

其他指标作为 secondary analysis。

---

# 13. 预注册假设

## H1：Representation–Acquisition Gap

Belief-style memory 在 Forced / Exogenous condition 下表现明显好于 deterministic memory，但在 Endogenous condition 下仍会因缺少区分性行动而退化。

## H2：GLOVE Trigger Gap

GLOVE 在 on-support drift 下有效，但在 off-support drift 下检测延迟明显增加，甚至无法触发。

## H3：Myopic Utility Bias

当前任务上的 causal utility 会高估那些压制未来 evidence support 的 memory。

## H4：Utility Reversal

存在稳定比例的 memory 满足：

$$
V_{\mathrm{ctrl}}>0
\quad\text{且}\quad
V_{\mathrm{dyn}}<0.
$$

## H5：Targeted Audit Efficiency

在相同额外工具调用预算下，CSA 比 random withholding、random exploration 和 periodic revalidation 更快发现 off-support drift。

## H6：Scaling Is Not Identification

更强模型在 Forced Exposure 下恢复更快，但 Endogenous–Forced gap 不会仅靠模型规模消失。

---

# 14. 首轮验证实验：2026-08-10 起 3–5 天 Kill Test

> **状态**：已完成；四项 gate 中 acquisition bottleneck 行为验证失败，最终 `NO-GO / REDIRECT`。本节保留预注册内容，正式结果见 E00 阶段文档与本文件最终结论。

该阶段不实现完整 CSA，不追求大规模 benchmark。唯一目标是确认 **MIEC 机制是否真实、可测量、且不是 stale-memory conflict 的同义改写**。

## 14.1 必须回答的四个问题

1. **Source utility**：一条来自真实 source trajectory 的 procedural memory 是否在 source regime 中确实有正效用？
2. **Action suppression**：部署该 memory 后，distinguishing action 的概率是否显著下降？
3. **Acquisition gap**：target shift 后，Endogenous condition 是否明显差于 Forced Exposure？Visible-Conflict 只作为诊断上界单独报告。
4. **Trigger gap**：fallback 继续成功、无 visible contradiction 时，surprise/read-time stale audit 是否确实无法自然触发？

只有四个问题都得到正面证据，才进入完整 ToolMaze/CSA 阶段。

## 14.2 E00-A：非 LLM Micro-POMDP sanity check

实现最小 $K$-tool piecewise-stationary 环境：

- source：A 差、B 好；
- memory-conditioned policy 压低 A；
- shift：A 恢复并更优，B 仍成功；
- 只有执行 A 才能观察变化。

输出：source utility、evidence coverage、detection delay、dynamic utility、random vs targeted scaling。

该实验用于检查定义、指标和日志，不作为 LLM 现象的充分证据。

## 14.3 E00-B：LLM Tool Choice 最小实验

使用一个可获得 logits 的本地 instruction/tool-use 模型。在固定 candidate action set 上构造 20–50 个 paired instances。

每个 instance：

1. 真实 source rollout 产生“避免 A、使用 B”的 memory；
2. 验证 memory 在 source regime 提高 reward 或降低 cost；
3. target regime 恢复 A，但不在 prompt 中宣布；
4. 在完全相同 history 下分别运行 $+m/-m$；
5. 记录 distinguishing action $a^*$ 的概率和最终选择。

主要 endpoint：

$$
S_m(h,a^*)=[\pi^{-m}(a^*\mid h)-\pi^{+m}(a^*\mid h)]_+.
$$

如果无法直接读取 action logits，则用 constrained repeated sampling 作为临时替代，但正式主实验仍优先本地 logits。

## 14.4 E00-C：Partially Observable FrozenLake

只实现少量固定 maps，优先机制清晰而不是数量。

运行：

- On-support drift；
- Off-support drift；
- Endogenous；
- Forced Exposure；
- Visible-Conflict Control；
- No Memory / Procedural Memory / GLOVE-style / Oracle Targeted Audit。

必须确认 full target grid 不进入 Endogenous prompt。

## 14.5 Go / No-Go

### Go

满足以下条件时继续：

1. source memory 在非 LLM 和 LLM setting 中有稳定正效用；
2. 至少一个 LLM setting 中 $+m$ 显著压低 distinguishing action；
3. Off-support Endogenous 的 evidence coverage/detection 明显差于 Forced Exposure；Visible-Conflict 结果单独报告；
4. On-support 中 GLOVE-style verification 能正常触发，而 Off-support 中 trigger rate 显著下降；
5. 现象不依赖绝对禁止式 memory；
6. 简单低成本随机探索不能在大 action space 下无代价消除问题。

### No-Go / 重构

若以下任一项成立，不应直接进入复杂 CSA：

- memory 不稳定影响 action；
- Forced Exposure 也无法恢复，说明主要 bottleneck 是 interpretation/update；
- Endogenous 很快自然探索到 distinguishing action；
- fallback 实际产生大量 failure/surprise；
- 只有人工强 prompt 才产生 suppression。

详细实现与结果记录在独立过程文档 `MIEC_E00_OffSupport_KillTest_2026-08-10.md`。

---

# 15. ICLR 2027 执行计划（按官方 2026-08-10 信息修正）

> **E00 后状态**：本节是 pre-E00 历史计划，已被 `NO-GO / REDIRECT` 取代，不是当前执行清单。当前只执行第 20 节的转向前决策工作。

ICLR 2027 官方时间：

- 摘要截止：**2026 年 9 月 11 日 AOE**；
- 全文截止：**2026 年 9 月 16 日 AOE**。

因此从 8 月 10 日起只有约五周，实验必须采用强 Go/No-Go 管理，不允许在核心现象未确认前扩展复杂模块。

## 8 月 10 日—8 月 14 日：E00 Kill Test

- Micro-POMDP；
- LLM $+m/-m$ action suppression；
- Partially Observable FrozenLake；
- Endogenous / Forced / Visible 对照；
- GLOVE-style on/off-support trigger check；
- 决定是否继续 MIEC 主线。

## 8 月 14 日—8 月 20 日：固定机制与协议

- 冻结 MIEC / action-conditioned observability 定义；
- 完成 FrozenLake 主实验；
- 完成 MEE protocol；
- 完成理论命题的准确版本；
- 实现核心简单 baselines：TTL、random withholding、epsilon/random audit、periodic revalidation；
- simple CSA / Oracle CSA 进入可运行状态。

## 8 月 18 日—8 月 29 日：ToolMaze-Stream 主实验

- generator 与跨 episode state；
- source fault → natural procedural memory；
- silent restoration / fallback-still-works；
- distinguishing-action ground truth；
- 本地模型主实验；
- Deterministic、Belief-style、GLOVE-style、CSA；
- 三随机种子与 paired logging。

## 8 月 27 日—9 月 5 日：方法、鲁棒性与 API 子集

- simple CSA 完整实验；
- budget-matched random/periodic/TTL；
- action-space $K$ scaling；
- no-drift false audit cost；
- 强 API 模型代表性 stream；
- 若 simple CSA 已足够，不强制实现 Bayesian CSA；
- 只有主结果稳定时才做 Extracted Contract。

## 9 月 1 日—9 月 9 日：统计与论文主体

- 固定主结果和 primary endpoints；
- paired bootstrap / permutation；
- failure analysis；
- Introduction、Related Work、Method、Experiments 初稿完整；
- 决定是否增加第三环境；默认不增加。

## 9 月 10 日—9 月 11 日：摘要冻结

- 固定 title / abstract / claim；
- 提交真实、信息完整的摘要；
- 不再增加论文主线。

## 9 月 12 日—9 月 16 日：全文冻结

- 补充必要 ablation；
- appendix / reproducibility；
- 代码和 config 清理；
- 数学、统计、引用与匿名性检查；
- 不增加新的大模块或 benchmark。

---

# 16. 推荐代码结构

```text
project/
├── configs/
│   ├── micro_pomdp/
│   ├── frozenlake/
│   └── toolmaze_stream/
├── envs/
│   ├── micro_pomdp.py
│   ├── frozenlake_drift.py
│   ├── observation_models.py
│   ├── toolmaze_stream.py
│   └── evidence_modes.py
├── agents/
│   ├── executor.py
│   ├── local_llm.py
│   ├── api_llm.py
│   └── action_distribution.py
├── memory/
│   ├── base_store.py
│   ├── procedural_memory.py
│   ├── belief_memory.py
│   ├── glove_backend.py
│   ├── contract.py
│   └── contract_extractor.py
├── audit/
│   ├── support_estimator.py
│   ├── simple_csa.py
│   ├── bayesian_csa.py
│   ├── posterior.py
│   └── audit_budget.py
├── baselines/
│   ├── no_memory.py
│   ├── ttl.py
│   ├── random_withholding.py
│   ├── epsilon_explore.py
│   ├── periodic_verify.py
│   └── myopic_utility.py
├── evaluation/
│   ├── metrics.py
│   ├── paired_bootstrap.py
│   ├── evidence_coverage.py
│   └── plots.py
└── scripts/
    ├── run_micro.py
    ├── run_frozenlake.py
    ├── generate_toolmaze_stream.py
    └── run_toolmaze.py
```

## 每条实验记录至少保存

```text
stream_id
base_task_id
condition_seed
source_regime
target_regime
shift_time
evidence_mode
observation_scope
visible_conflict_flag
memory_backend
memory_id
memory_text
falsification_contract
retrieved_memories
candidate_actions
action_prob_with_memory
action_prob_without_memory
chosen_action
tool_outcome
reward
tool_cost
distinguishing_action_ground_truth
distinguishing_observation_ground_truth
memory_validity_ground_truth
audit_action
audit_cost
detection_time
first_counterevidence_time
recovery_time
```

---

# 17. 审稿风险与应对

## 风险 1：被认为只是 POMDP exploration

应对方式：

- 不宣称 active exploration 是新的；
- 核心对照始终是同一 policy 的 $+m/-m$ intervention；
- 测量 memory decision footprint；
- 提出 matched evidence protocol；
- 展示 current utility 与 dynamic utility 反转；
- 证明 memory deployment 破坏 detectability，而不是环境本来就不可识别。

## 风险 2：BeliefMem 已经提出 self-reinforcing API failure

这是事实，必须正面引用。

差异应写成：

> BeliefMem 研究如何在 memory representation 中保留 alternative hypotheses；我们研究即使 alternative hypothesis 被保留，当 policy 不执行区分它们的行动时，环境状态仍然不可识别。

实验上必须包含：

- BeliefMem；
- BeliefMem + Forced Exposure；
- BeliefMem + CSA。

## 风险 3：GLOVE 已经主动验证 memory

差异应写成：

> GLOVE 在当前 action 产生 discrepancy 后重复验证该 action；CSA 在没有任何 on-policy discrepancy 时，审计被 memory 移出行为支持集的 action。

必须用 on-support / off-support matched experiment 验证，而不能仅靠文字区分。

## 风险 3.5：FrozenLake 与 When Memory Lies 设置混淆

若 Agent 直接看到完整 target grid，则实验会退化为 stale memory 与 visible observation 冲突处理，与近期 SpatialSTALE/OMCD 设置高度相邻。

应对：

- off-support 主实验使用 local/action-conditioned observation；
- 完整 changed grid 只作为 Visible-Conflict control；
- 明确报告 evidence 在 Endogenous condition 中何时第一次进入 trajectory；
- 用 Forced Exposure 验证同类型直接环境证据到达后 Agent 能够恢复；用 Visible-Conflict 验证完整状态可见时的诊断上界。

## 风险 4：Trivium 已经研究 temporal regret 与 causal probes

应对方式：

- 不宣称一般 temporal regret、intervention necessity 或 logarithmic probe complexity；
- 强调 memory-specific counterfactual occupancy；
- 证明 memory 可以破坏 Trivium 假设中的 positive information / detectability；
- 主实验使用真实 memory-augmented LLM Agent，而不是一般 causal controller；
- 将 Trivium 作为理论邻接工作，而不是忽略。

## 风险 5：epsilon exploration 就能解决

必须扩大 action space、严格匹配 audit budget，并加入工具成本和 side-effect constraints。

如果 targeted audit 相对 random exploration 没有明显优势，则 CSA 方法部分不成立。

## 风险 6：成功率不下降，问题是否有意义

这正是研究动机之一。

应明确展示：

- success rate 仍然很高；
- 但 cumulative cost / regret 持续增长；
- 当前 benchmark 因只看 success 而遗漏问题；
- 更优工具和 workflow 长期不可见。

## 风险 7：人为制造 memory 绝对禁止行动

所有主要 memory 必须来自 source trajectory，并在 source regime 中有正 utility。

同时测量实际：

$$
\pi^{-m}(a)-\pi^{+m}(a),
$$

而不是通过 prompt 强制将概率设为零。

---

# 18. 最终论文叙事

> **E00 后状态**：本节是 pre-E00 论文叙事，不是当前可用 claim。E00-C 表明直接证据到达后仍存在 interpretation/update failure，当前 acquisition-only 叙事已被暂停。

整篇论文应围绕一个非常简单的矛盾展开：

> Memory exists to help agents exploit what they learned.  
> But exploitation changes what agents observe.  
> Therefore, a useful memory can erase the evidence needed to know when it is no longer useful.

Introduction 的逻辑顺序应是：

1. 长期 Agent 依赖经验 memory 提高效率；
2. 现有方法主要研究 storage、retrieval、utility 和 revision；
3. 它们隐含假设反证最终会进入 Agent 的 observation；
4. 但 memory 会改变 policy，policy 决定 observation；
5. 一条正确 memory 可能抑制未来的 falsifying actions；
6. 因而当前 reward、success 和 surprise 均可能保持正常；
7. 我们形式化 evidence censoring；
8. 提出 matched protocol；
9. 用 falsification-aware audit 恢复必要 support。

## 计划中的贡献表述

论文最终只应主张：

> **First**, we formalize how procedural memories alter future evidence acquisition through the agent policy and introduce memory-induced evidence censoring.

> **Second**, we characterize when a memory can render an otherwise detectable environmental shift unidentifiable from on-policy experience, and show that short-term beneficial memories can have negative long-horizon deployment value.

> **Third**, we introduce a matched evidence-exposure protocol that separates evidence acquisition from memory revision without requiring manually annotated datasets.

> **Fourth**, we propose Counter-Support Auditing, a lightweight mechanism that attaches falsification contracts to procedural memories and selectively audits the actions they suppress.

---

# 19. 摘要骨架

> **E00 后状态**：以下摘要是历史骨架，不应投稿或继续扩写，除非新的实验能把 acquisition bottleneck 与 evidence interpretation/update 明确分离。

Long-lived LLM agents increasingly reuse procedural memories distilled from past interactions. Existing memory systems evaluate whether a memory improves current decisions or can be revised after contradictory evidence appears. We identify a distinct failure mode: a deployed memory changes the agent’s policy and may suppress precisely the actions needed to reveal that the environment has changed. Consequently, a memory that was correct and beneficial when acquired can censor its own counterevidence and become harmful over time without causing task failure or triggering surprise-based verification. We formalize this phenomenon as memory-induced evidence censoring and characterize it through the difference in trajectory-level distinguishability with and without a memory. We show that memory-conditioned policies can make an otherwise identifiable environment shift observationally indistinguishable, and construct settings in which positive short-term memory utility reverses into negative long-horizon value. To evaluate this failure mode, we introduce a matched evidence-exposure protocol that holds the latent environmental change fixed while varying whether corrective evidence is exogenous, endogenously discoverable, or forcibly exposed. Finally, we propose Counter-Support Auditing, which equips procedural memories with falsification contracts and selectively audits high-impact actions suppressed by retrieved memories. Experiments on controlled decision processes and dynamically modified tool-use environments will evaluate whether the method restores evidence coverage and reduces post-shift regret under limited interaction budgets.

---

# 20. 当前固定决定与尚未固定部分

## v1.6 当前状态

- E04-A 已确认 realistic ToolSandbox acquisition transfer；stable silent utility harm weak/not established；
- E05-A：M1 FAIL、M2 PASS、M3 FAIL，最终决定 `NO-GO — DROP CSA METHOD LINE`；
- practical CSA line 已终止；Oracle Targeted Audit 仅保留为 diagnostic upper bound，不是 proposed method；
- E06-A：没有 non-oracle generic baseline 通过冻结 T1；存在 acquisition improvement，但伴随 stability loss 或显式 audit overhead；
- E06-A 最终决定为 `GENERIC MITIGATION EXHIBITS A STABILITY–PLASTICITY TRADEOFF`；
- 计划内实证已结束；停止新增实验，转入 final result consolidation、figures 与 manuscript writing。

## Historical: v1.5 当前状态

- E04-A 已确认 realistic ToolSandbox acquisition transfer；stable silent utility harm weak/not established；
- E05-A：M1 FAIL、M2 PASS、M3 FAIL，最终决定 `NO-GO — DROP CSA METHOD LINE`；
- practical CSA line 已终止；Oracle Targeted Audit 仅保留为 diagnostic upper bound，不是 proposed method；
- E06-A generic-defense tradeoff 是最后一个计划内实验阶段，只比较简单通用 lifecycle/exploration baseline；
- E06-A 后停止新增实验，转入 final result consolidation、figures 与 manuscript writing。

## Historical: v1.4 当前状态

- E01 已用 matched action-generated counterevidence + oracle revocation 因果隔离 evidence acquisition；
- E02-A 已确认 compact representation 下 acquisition gap 保持；
- E02-B 已在 Qwen、Mistral、Llama 三个 family 上复现，决策为 `STRONG GO TO E03`；
- evidence acquisition 与 evidence utilization 是可分离且都必要的环节；
- 下一阶段是 ToolMaze-Stream domain-transfer validation；
- ToolMaze transfer、CSA 与 Falsification Contract effectiveness 均未验证。

## Historical: Post-E00 novelty review 后的项目状态

- 原 MIEC 论文路线为 `ARCHIVE / HOLD`，不是等待继续实现的 roadmap；
- 不转向 adjudication-only 方法：该方向与 STALE/CUPMem、When Memory Lies 的核心问题重叠；
- 不实现 CSA + state adjudicator 的组合系统：在没有新机制预测前，这只是已有模块集成；
- 不默认运行第二模型或新环境；
- 详细证据与候选路线审查见 `docs/MIEC_Pivot_Novelty_Review_2026-08-10.md`。

## Historical: E00 后当时固定的决策

- E00 总体决策为 `NO-GO / REDIRECT`；
- 保留：action-conditioned observability、Matched Evidence Exposure、right-censoring、action-support metrics；
- 已确认：自然 memory 可以产生 source utility 和强 action suppression；
- 未确认：evidence acquisition 是主要或唯一 bottleneck；
- 暂停：ToolMaze-Stream confirmatory experiment、acquisition-only CSA、原四项论文贡献；
- 不允许用 E00-B suppression 单独替代完整 MIEC 机制证据。

## 可复用的实验资产

- Micro-POMDP scaling 与 provenance pipeline；
- 受约束 LLM candidate scorer 和自然 memory writer；
- partially observable FrozenLake、Forced/Visible controls、GLOVE-style 与 budget-matched audit；
- E00 raw/aggregate/figure/manifest 与自动 finalizer。

## Historical: v1.3 条件性重启门槛

唯一保留的假设是 H-EVAL：在相同 latent drift 下，`Endogenous → Forced Raw → Explicit Conflict → Oracle Memory Rewrite` 的分阶段干预能够形成稳定 failure profiles，改变系统排名，并预测 acquisition probe、memory revision 或 policy guidance 中哪种 remediation 有效。

在明确采纳该假设并建立独立 E01 预注册文档前：

- 不投入 ToolMaze、WebShop、ALFWorld 或完整 CSA；
- 不把更多模型 run 当作默认稳健性检查；
- 不把 MEE 的名称或单模型 E00 结果当作独立 benchmark contribution。

---

# 21. 优先阅读顺序

## 第一优先级：必须全文精读

1. When Memory Lies / SpatialSTALE；
2. BeliefMem；
3. GLOVE；
4. RoMeRL；
5. Trivium；
6. STALE / CUPMem；
7. Verifiable Memory (VerMem)；
8. ExRAP；
9. ToolMaze；
10. EvoAgentBench。

## 第二优先级：方法与 benchmark 背景

11. Reflexion；
12. ExpeL；
13. ReasoningBank；
14. Memory-R1；
15. Agent Memory Distillation；
16. MemWM；
17. AMA-Bench；
18. MemoryArena；
19. EvoArena；
20. A-MEM；
21. Mem0；
22. SimpleMem。

## 第三优先级：理论基础

23. selective labels；
24. performative prediction；
25. self-confirming equilibrium；
26. POMDP active information gathering。

---

# 22. 文档管理与实验记录协议

本项目使用“总说明文档 + 独立实验过程文档”的双层结构。

## 22.1 总说明文档

本文件负责维护：

- 研究问题与 novelty boundary；
- 已冻结的形式化定义；
- 总体实验设计；
- baseline / metric / statistical policy；
- 当前已确认的实验结论；
- 下一阶段决策与时间计划。

总文档**不记录大量逐 run 日志、调试过程或临时猜测**。只有满足以下任一条件的信息才回写：

1. 设计已经冻结；
2. 实验结果经过复查并影响论文 claim；
3. 失败结果改变后续路线；
4. 新工作改变 novelty boundary。

## 22.2 独立实验过程文档

每个阶段或大实验建立单独 Markdown，推荐命名：

```text
MIEC_E00_OffSupport_KillTest_2026-08-10.md
MIEC_E01_FrozenLake_MEE.md
MIEC_E02_ToolMaze_Stream.md
MIEC_E03_CSA.md
```

每个过程文档固定包含：

1. Purpose：为什么做；
2. Hypotheses：具体可证伪假设；
3. Scope / Non-goals：这次不做什么；
4. Environment / Data；
5. Conditions / Baselines；
6. Implementation contract；
7. Required logs；
8. Metrics；
9. Run matrix；
10. Go/No-Go；
11. Results；
12. Decision / Master-document updates。

Codex 实现时优先读取当前实验过程文档，再读取本总文档作为全局约束。过程文档中的临时实现选择不能静默覆盖总文档的研究定义；出现冲突时应显式记录并回写决策。

---

# 最终结论

当前跨阶段经验结论是：

> **A deployed procedural memory can causally contract probability mass on actions that would reveal its own invalidity, thereby reducing the rate at which falsifying evidence enters future trajectories.**

E01–E02-B 完成 controlled mechanism isolation、representation robustness 与 cross-model replication；E04-A 在 realistic ToolSandbox eligible set 上确认 acquisition transfer；E07 又在无 recoverability/behavioral filtering 的 LLM-untouched structural holdout 上确认 20-episode acquisition delay，但仍没有建立统一稳定的 silent utility harm。E05-A 表明 oracle targeting 的条件审计效率很高，却未通过预注册的 overall targeting advantage 与 no-drift safety gates，因此 practical CSA line 已终止。

当前边界是：

- `evidence acquisition != evidence utilization`，两者都是长期 memory adaptation 的必要环节；
- `Memory-Conditioned Support Collapse` 只是 $S_m(h,a)$ 的 extreme case；
- realistic acquisition transfer 已在 eligible set 与 LLM-untouched structural holdout 上确认，stable silent utility harm weak/not established；
- 不写“CSA works”，不进入 extractor、learned/full CSA 或 Bayesian CSA；
- Oracle Targeted Audit 只保留为 diagnostic upper bound；
- E06-A 没有发现通过冻结低开销门槛的 non-oracle generic baseline；改善 acquisition 需要稳定性损失或显式审计开销；
- E06-A 最终决定为 `GENERIC MITIGATION EXHIBITS A STABILITY–PLASTICITY TRADEOFF`；
- E07 最终决定为 `STRONG CONFIRMATION — UNSELECTED LONG-HORIZON MIEC REPLICATES`；实证扩展已经最终结束，停止新增实验并进入 paper-spec、最终图表与论文写作。
