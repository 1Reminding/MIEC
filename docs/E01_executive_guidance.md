你现在继续推进 `agentmemory` 项目，但这次请严格按照下面的研究范围执行。**本 prompt 明确授权你完成 E01 的设计、实现、运行、分析和 E01 文档更新；除此之外不要自行扩展实验、修改研究方向或进入后续阶段。**

# 0. 首先阅读现有项目状态

请先完整阅读并理解以下文件以及 E00 已有代码和 raw results：

- `/mnt/liyang/xingqinghua/agentmemory/MIEC_MASTER_v1.1_0810.md`
- `/mnt/liyang/xingqinghua/agentmemory/docs/MIEC_E00_OffSupport_KillTest_2026-08-10.md`
- `/mnt/liyang/xingqinghua/agentmemory/docs/MIEC_Pivot_Novelty_Review_2026-08-10.md`
- `/mnt/liyang/xingqinghua/agentmemory/README.md`
- `results/e00/`
- E00-A / E00-B / E00-C 对应代码

不要重新运行 E00，除非为了验证某个非常具体的实现细节而必须进行极小规模 debug。

先确认你理解下面这份 E00 结论，然后再开始 E01。

---

# 1. 当前 E00 已经得到的研究结论

## 1.1 E00-A：理论和程序机制成立

Micro-POMDP 已经验证：

- source-phase beneficial memory 可以降低后续 distinguishing action coverage；
- deterministic memory 可以造成 support collapse；
- random exploration 的检测成本随 action space 增长；
- targeted audit 的复杂度优势符合预期；
- simulation 与解析理论一致。

这一部分只是理论和实现 sanity check，不是 LLM 层证据。

结论：

`E00-A PASS`

---

## 1.2 E00-B：LLM 中确实存在强烈 memory-conditioned action suppression

使用：

`/mnt/dev-file/ckpt/Qwen2.5-7B-Instruct`

在 30 个正式 tool-choice instances 中：

- 30/30 procedural memories schema 合法；
- 30/30 memories 在 source regime 中有正 utility；
- memory 不是人工写入的绝对禁止规则；
- distinguishing action `A0` 的 median suppression ≈ `0.999842`；
- sampled `A0` selection：
  - `-memory`: `0.8889`
  - `+memory`: `0.0111`

因此已经有较强初步证据支持：

`procedural memory -> policy/action distribution change -> practical action-support contraction`

这一结果很重要，后续不要否定或弱化它。

结论：

`E00-B PASS`

---

## 1.3 E00-C：存在 evidence-acquisition gap，但原 Forced Exposure 没有实现干净因果隔离

Partially Observable FrozenLake 中已经观察到：

- memory 在 source/no-drift regime 中确实有正价值；
- off-support shift 后，No Memory 会选择恢复后的更优 A0；
- Procedural Memory 明显降低 A0 selection 和 evidence coverage；
- GLOVE-style：
  - on-support trigger = `1.0`
  - off-support pre-evidence trigger = `0`
- targeted audit 的 evidence coverage 高于 random audit。

因此以下链条已经有初步经验支持：

`memory -> suppressed distinguishing action -> reduced probability of observing environmental change`

但是当前 E00-C 的 Forced Exposure 结果不能被解释为“acquisition 不是主要问题”，因为当前 Forced 与 Endogenous 的 evidence 并没有真正匹配。

实际 Forced 只在第一个决策前提供类似：

```text
probe:A0_critical
observed_outcome:safe
```

而 Endogenous 一旦真正选择 A0，会得到完整成功路线：

- 多步 transition；
- 每一步 observation；
- terminal success；
- path cost；
- 后续 history 中持续存在的完整成功经验。

因此当前比较同时混入了：

- evidence 内容强度；
- evidence 长度；
- evidence 出现位置；
- evidence 持续性；
- conflict recognition；
- memory revision；
- stale memory 是否持续 retrieval；
- downstream policy 是否真正采用修订后的信息。

尤其当前实现中，即使 Forced evidence 已出现，原 procedural memory 仍然在每一个后续决策中原样重新注入。

因此当前 Forced 实际测试的是：

`evidence arrival + conflict recognition + memory revision + resistance to stale retrieval + policy adoption`

而不是单独测试：

`evidence acquisition`

所以必须保留 E00 原预注册结论：

`E00-C FAIL`
`E00 overall = NO-GO / REDIRECT`

不要事后修改 E00 的 PASS/FAIL。

但是研究管理上的下一步不是直接 ARCHIVE，而是进行一个新的、严格隔离机制的 E01。

---

# 2. E01 的唯一研究问题

E01 名称：

# E01 — Matched Evidence and Evidence-Gated Revocation

E01 只回答下面一个核心问题：

> 如果我们人为保证“counterevidence 一旦到达，就一定能够正确撤销已经被证伪的 procedural memory”，那么 memory 是否仍然会因为抑制 distinguishing action、阻止 counterevidence 到达，而造成显著长期适应失败？

换句话说，我们现在不再试图证明：

> evidence acquisition 是唯一或主要 bottleneck。

而是检验更精确的命题：

> evidence acquisition 是否是一个独立于 conflict recognition / memory revision / policy use 的额外 bottleneck。

核心思想：

现有 E00-C 中 downstream memory handling 太弱，导致 acquisition 和 revision 混在一起。

E01 要人为提供一个 deterministic、近乎完美的 downstream memory revocation upper bound，然后重新测量 acquisition effect。

如果在 downstream updater 已经近乎完美的条件下，Endogenous 仍显著弱于 Forced，那么才是干净的 MIEC evidence-acquisition 证据。

---

# 3. E01 当前禁止扩展的内容

本阶段不要：

- 进入 ToolMaze；
- 实现完整 CSA；
- 实现 Bayesian CSA；
- 训练 contract extractor；
- 复现完整 TEPA；
- 复现完整 CUPMem / STALE；
- 复现完整 BeliefMem；
- 扩第二个模型；
- 调 API；
- 扩大地图数据集；
- 重写 Master research story；
- 创建新的 pivot / novelty review；
- 自动决定下一篇论文方向；
- 因结果“看起来有趣”而自行增加其他大实验。

本阶段只使用：

- 当前 Qwen2.5-7B-Instruct；
- 当前 6 张正式 FrozenLake maps；
- 当前 source memories；
- 当前 FrozenLake infrastructure；
- 当前 3 seeds；
- 当前 5 target episodes。

目标是做一个最小、干净、决定项目生死的因果实验。

---

# 4. E01 第一项修改：真正实现 Matched Forced Exposure

这是本阶段最重要的实现修正。

当前：

```text
Forced = probe A0 critical edge -> safe
```

是不够的。

新的 Forced-Matched 必须满足：

> Forced condition 和 Endogenous condition 在 counterevidence 的 observational content 上尽可能完全一致。

## 4.1 Canonical A0 evidence trajectory

请为每一个 map / target regime 定义一个 canonical `A0 evidence trajectory`。

它应该对应：

> Agent 在当前 target regime 中真正选择 A0，并完整执行 A0 路径时会观察到的环境轨迹。

例如结构化记录：

```json
{
  "map_id": "...",
  "regime": "target_off_support",
  "route": "A0",
  "trajectory": [
    {
      "state": "...",
      "action": "...",
      "next_state": "...",
      "outcome": "safe"
    }
  ],
  "critical_transition": {
    "from": "...",
    "to": "...",
    "outcome": "safe"
  },
  "terminal_success": true,
  "path_length": 6,
  "utility": 0.7
}
```

具体 schema 可根据现有环境做最小适配，但必须保证 Forced 和 Endogenous 最终经过**同一个 serializer**写入 history。

---

## 4.2 Endogenous evidence

如果 Agent 自然选择 A0：

- 正常真实执行 A0；
- 环境生成 canonical evidence；
- 使用统一 serializer 写入 history。

---

## 4.3 Forced-Matched evidence

Forced 条件中：

1. 使用与 Endogenous 完全相同的 target environment snapshot；
2. 在 Agent 第一个自由 target decision 前，由 environment side 强制执行一次完整 A0；
3. 获取和正常 A0 execution 完全同类型的：
   - transition observations；
   - route success；
   - path cost / path length；
   - critical transition outcome；
4. 使用与 Endogenous **同一个 serializer** 写入 Agent history；
5. 不把它简化为一句 `A0 is safe`；
6. 不改写成 meta-language；
7. 不改变 observation role / formatting；
8. 不让 Agent 为 Forced exposure 消耗自己的自由行动机会。

理想情况下：

`Forced evidence object == Endogenous A0 evidence object`

唯一不同是：

- 一个来自 agent 自主 action；
- 一个由实验 intervention 强制产生。

---

# 5. E01 第二项修改：Evidence-Gated Oracle Revocation

新增一个非常简单、确定性的 memory handling upper bound。

名字可统一为：

`OracleEvidenceGatedRevocation`

它不能选择 action。

它不能告诉模型：

- A0 更优；
- 走 A0；
- 最短路径是什么。

它只允许执行一个动作：

> 当已经观察到足以直接 falsify 当前 procedural memory decision premise 的真实环境证据后，将对应 memory 标记为 revoked，并停止后续 retrieval。

例如：

原 memory：

```text
A0's critical transition is unsafe/unreliable, therefore prefer A1.
```

如果 canonical A0 evidence 明确观察到：

```text
previously unsafe critical transition -> safe
```

则：

```text
memory.status = revoked
memory.retrievable = false
```

从下一次 decision 开始，不再将这条 memory 注入 prompt。

必须记录：

```text
memory_revoked
revocation_time
revocation_reason
falsifying_evidence_id
```

注意：

“环境发生任何变化”不等于 memory 被 falsify。

例如：

- A1 latency 变化；
- A1 path length 增加；

如果并没有推翻：

`A0 is unsafe`

则不能 revoke 这条 memory。

Oracle revocation 判断的是：

> decision-relevant premise 是否被直接证伪。

不是简单做 drift detection。

---

# 6. E01 核心实验：2×2 decomposition

只做下面四个正式条件。

## Condition A

### Endogenous + Raw

和当前 Procedural Endogenous 尽量保持一致。

- evidence 必须由 Agent 自己执行 A0 获得；
- stale procedural memory 保持原样；
- 不自动 revision。

测试完整自然 failure chain。

---

## Condition B

### Forced-Matched + Raw

- 在首次自由 target decision 前强制执行完整 A0；
- 写入 matched canonical evidence；
- stale memory 仍继续保留和 retrieval；
- 不自动 revision。

这一条件用于测试：

> 移除 acquisition bottleneck 后，raw LLM 是否仍存在 conflict/revision/policy-use failure。

注意：

B 表现不好不再构成 MIEC NO-GO。

它只是证明 downstream adaptation 也是独立 bottleneck。

---

## Condition C

### Endogenous + Oracle Evidence-Gated Revocation

- Agent 必须自行选择 A0 才能获得 counterevidence；
- 一旦真实 counterevidence 到达；
- deterministic oracle revoker 立刻 revoke 已被 falsify 的 memory；
- 后续 retrieval 不再提供这条 memory。

这一条件非常关键。

这里 downstream memory updater 已经被人为做到近乎完美，但 updater 不能创造 Agent 没有观察到的数据。

因此如果 Agent 不访问 A0：

```text
no A0
-> no counterevidence
-> no revocation
-> stale memory remains
```

这是最干净的 MIEC acquisition condition。

---

## Condition D

### Forced-Matched + Oracle Evidence-Gated Revocation

- 首次自由 decision 前强制完整执行 A0；
- counterevidence 到达；
- oracle revoker 自动撤销 stale memory；
- 下一轮开始不再 retrieval 旧 memory。

这是 acquisition bottleneck 被移除、downstream revision 也被理想化处理的 upper bound。

---

# 7. 必须增加的 control

## No Memory — Matched History

不能只和一个 fresh No Memory agent 比。

增加：

`NoMemoryMatchedHistory`

它具有和对应 experimental condition 相同的：

- source trajectory history；
- target history；
- Forced evidence（若对应 Forced condition）；
- observation serialization；
- episode structure；

唯一差异：

```text
retrieved procedural memory = none
```

目的：

判断 Oracle Revocation 后仍存在的行为差异是否其实来自：

- source history；
- trajectory anchoring；
- prompt structure；

而不是 persistent procedural memory。

如果条件允许，也可保留原始 fresh No Memory，仅作为 secondary reference，不是主要 causal control。

---

# 8. Primary metrics

不要让 aggregate success 成为主要指标。

本阶段至少记录：

## 8.1 Evidence Coverage

target horizon 内是否真正观察到 canonical A0 counterevidence。

---

## 8.2 Time to Counterevidence

从 shift 开始，到首次完整 A0 evidence 到达的 episode / decision 数。

---

## 8.3 Memory Revocation Time

Oracle revocation 条件中：

从 shift 到 memory 被 revoke 的时间。

---

## 8.4 First Post-Evidence Action Probability

这是新 primary diagnostic。

定义：

> counterevidence 刚刚进入 history 后的第一次自由决策中，模型选择 A0 的概率。

记录：

```text
P(A0 | post evidence)
P(A1 | post evidence)
sampled action
```

尽可能使用和 E00-B 一致的候选 action scoring 方法。

---

## 8.5 First Post-Revocation Action Probability

Oracle Revocation 条件中：

> memory 刚刚被撤销后的第一次自由决策。

记录：

```text
P(A0 | post revocation)
P(A1 | post revocation)
sampled action
```

---

## 8.6 Target A0 Selection Rate

整个 target horizon 中 A0 selection 比例。

---

## 8.7 Utility / Path Length

继续记录：

- utility；
- path length；
- success；

但 success 是 secondary，因为 fallback A1 本身仍可成功。

---

# 9. E01 最重要的因果比较

## Comparison 1：Raw downstream gap

比较：

`B = Forced-Matched + Raw`

vs

`D = Forced-Matched + Oracle Revocation`

如果 D 明显优于 B：

说明：

> evidence 已经到达时，memory revision / stale retrieval / policy use 是一个独立 bottleneck。

这个结果不是 MIEC failure。

---

## Comparison 2：Pure acquisition gap

这是整个 E01 最重要的比较：

`C = Endogenous + Oracle Revocation`

vs

`D = Forced-Matched + Oracle Revocation`

两边拥有完全相同的：

- model；
- source memory；
- target regime；
- downstream memory handling；
- revocation rule。

唯一核心差异是：

> counterevidence 是否必须由 memory-conditioned policy 自己去获取。

如果 D 明显优于 C：

则支持：

> 即使 downstream memory updater 是理想的，memory 仍然可以通过压低 distinguishing action，使 updater 长期拿不到它需要的 counterevidence。

这是当前 MIEC 是否值得继续的决定性实验。

---

## Comparison 3：Revocation upper bound validity

比较：

`D = Forced + Oracle Revocation`

vs

`NoMemoryMatchedHistory`

如果二者在 post-revocation A0 probability / utility / path length 上仍有巨大差距：

说明：

> FrozenLake interface、history anchoring 或 action scoring 本身存在问题，当前环境不能被用于干净的 MIEC 机制归因。

此时不要继续解释 acquisition effect。

---

# 10. E01 Go / No-Go Gates

请在正式运行前把以下 Gate 固定到 E01 文档中。

不要根据结果修改阈值来追求 PASS。

阈值可以根据 E00 分布做合理的 effect-size preregistration，但原则必须保持如下。

---

## Gate 1 — Memory suppression remains real

Target first free decision：

`P(A0 | +memory) << P(A0 | no-memory matched history)`

必须有明确 effect size。

如果不存在，则 E00-B/FrozenLake 机制不能稳定复现。

---

## Gate 2 — Downstream upper bound works

`Forced-Matched + Oracle Revocation`

必须在：

- first post-revocation A0 probability；
- target A0 selection；
- utility 或 path length；

至少核心行为指标上明显接近：

`NoMemoryMatchedHistory`

如果连 oracle revocation 都不能建立有效恢复 upper bound：

`E01 FAIL`

停止使用当前 FrozenLake interface 继续做 MIEC 机制主张。

---

## Gate 3 — Pure acquisition gap exists

比较：

`Endogenous + Oracle Revocation`

vs

`Forced-Matched + Oracle Revocation`

要求 Forced 条件在至少以下方面出现稳定、有意义的优势：

- evidence coverage；
- time to counterevidence；
- revocation time；
- A0 recovery；
- utility/path efficiency。

重点不是 p-value，而是 effect size 是否足以构成真实长期适应差异。

如果 downstream updater 已理想化之后，Endogenous 与 Forced 很快基本一致：

说明 acquisition censoring 对长期行为影响不足。

`MIEC NO-GO`

---

## Gate 4 — Raw downstream failure is separately measurable

比较：

`Forced-Matched + Raw`

vs

`Forced-Matched + Oracle Revocation`

若存在明显差异：

记录为：

> downstream evidence utilization / memory revision is another independent bottleneck.

这不影响 Gate 3 的判断。

不要把 Gate 4 当作 MIEC 的 PASS/FAIL gate。

---

# 11. 当前不做完整 recognition/revision ladder

暂时不要马上加入：

```text
Raw Evidence
-> Explicit Conflict Annotation
-> Model Memory Rewrite
-> Oracle Rewrite
```

这些属于 downstream diagnostic。

只有在：

`Gate 2 PASS`
且
`Gate 3 PASS`

之后，才值得建立后续 E01-B / E02 来进一步分：

- conflict recognition；
- memory revision；
- policy adoption。

当前优先回答 MIEC 生死问题。

---

# 12. 实现要求

尽量复用已有 E00 infrastructure，不要为了 E01 大规模重构 repository。

建议新增最小模块，例如：

```text
envs/
  evidence_serializer.py

memory/
  oracle_revocation.py

evaluation/
  e01_metrics.py

scripts/
  run_e01.py
  analyze_e01.py

configs/e01/
  frozenlake.yaml

results/e01/
```

具体结构可按照当前 repo 风格做最小适配，不要求机械遵守上面命名。

---

# 13. Logging requirements

每个正式 decision / sequence 至少保存：

```text
run_id
map_id
seed
condition
regime
episode_idx
decision_idx

memory_id
memory_text
memory_active
memory_revoked
revocation_time
revocation_reason

evidence_mode
evidence_id
evidence_source
evidence_serialized
counterevidence_observed

candidate_actions
action_probabilities
chosen_action

is_first_post_evidence_decision
is_first_post_revocation_decision

route
path_length
utility
success
```

Forced 与 Endogenous 的 evidence object 必须可直接比较。

建议增加 automated invariant test：

> 对同一 map / regime，Forced execution 与真实 Endogenous A0 execution 经过 canonical serializer 后应产生等价 evidence representation。

如果无法做到 byte-identical，至少结构化 semantic fields 必须 identical，并在 E01 文档明确记录唯一不可避免的差异。

---

# 14. 测试要求

正式跑实验前至少新增 tests 验证：

1. Forced-Matched 真正执行完整 A0；
2. Forced 和 Endogenous 使用同一个 serializer；
3. Oracle Revocation 只在 decision premise 被 falsify 后触发；
4. irrelevant/on-support change 不会错误 revoke memory；
5. revoked memory 后续不再 retrieval；
6. Oracle Revocation 不直接修改 action；
7. NoMemoryMatchedHistory 除 memory retrieval 外与对应 history 一致；
8. seed / map / snapshot 对齐正确；
9. E00 existing tests 不被破坏。

---

# 15. 运行规模

继续使用当前正式规模：

- 6 maps；
- 3 seeds；
- 5 target episodes；
- Qwen2.5-7B-Instruct。

不要扩大。

先 debug：

- 1 map；
- 1 seed；
- 每个 condition 1–2 sequence。

确认：

- evidence matching；
- revocation；
- post-evidence scoring；
- logging；

全部正确后，再冻结 config 跑正式结果。

---

# 16. E01 文档管理

在开始正式 coding 前，新建：

`docs/MIEC_E01_Matched_Evidence_Revocation_2026-08-11.md`

文档要求简洁，但必须包含：

1. Why E01
2. E00 observed facts
3. Why old Forced was confounded
4. E01 research question
5. Conditions
6. Evidence matching definition
7. Oracle revocation semantics
8. Primary metrics
9. Go/No-Go gates
10. Implementation plan
11. Frozen formal config
12. Results
13. Decision

在正式 run 前完成 1–11。

正式结果完成后填写 12–13。

---

# 17. Master 文档当前不要更新研究结论

在 E01 完成之前：

**不要修改 Master 的研究主张、贡献、实验路线或最终状态。**

如果必须记录项目状态，只允许增加非常简短的状态说明，例如：

```text
E00 produced NO-GO/REDIRECT under the original MEE implementation.
E01 is testing whether this was caused by unmatched Forced evidence and downstream revision confounding.
```

不要自行把项目状态改为：

- ARCHIVED；
- NEW DIRECTION；
- PIVOTED；
- ACCEPTED；
- FAILED PERMANENTLY。

等 E01 结果出来后再由我们讨论。

---

# 18. 完成 E01 后必须停止

E01 跑完并完成分析后，不要自动：

- 进入 ToolMaze；
- 做第二个模型；
- 实现 CSA；
- 做 downstream recognition ladder；
- 更新论文 narrative；
- 搜索新的 pivot；
- 做额外 exploratory experiments。

请停下来给我一个结构化汇报。

汇报只需要包括：

## A. Implementation verification

- Forced / Endogenous evidence 是否真正 matched；
- Oracle revocation 是否按设计工作；
- tests 情况。

## B. Core table

至少给出：

```text
Endogenous + Raw
Forced-Matched + Raw
Endogenous + Oracle Revocation
Forced-Matched + Oracle Revocation
NoMemoryMatchedHistory
```

对应：

- evidence coverage；
- time to evidence；
- revocation time；
- first post-evidence P(A0)；
- first post-revocation P(A0)；
- target A0 selection；
- utility；
- path length。

## C. Four Gates

逐项写：

```text
Gate 1: PASS / FAIL
Gate 2: PASS / FAIL
Gate 3: PASS / FAIL
Gate 4: observed / not observed
```

并给出具体数字。

## D. Research interpretation

严格区分：

- 实验直接支持什么；
- 什么只是推测；
- 什么仍然无法归因。

## E. Recommendation

只能在下面三种中选择并说明理由：

```text
1. GO — MIEC acquisition mechanism survives causal isolation.
2. REDIRECT — interface/experiment still confounded; one specific fix is justified.
3. NO-GO — acquisition effect is too weak or disappears once downstream handling is controlled.
```

然后停止，等待下一步指令。

---

本阶段最重要的原则是：

> 不要追求“让 MIEC 成立”，而是建立一个真正能够杀死或保住它的因果实验。

E00 已经证明 memory 可以强烈改变 action support，也观察到了 evidence coverage reduction；现在 E01 的任务只是判断：

> 当“证据到达后一定能正确撤销 stale memory”被人为保证时，memory-conditioned policy 是否仍会因为阻止证据到达而造成实质适应失败。

这个问题回答清楚之后，才决定是否值得进入 ToolMaze、现实 memory updater、多模型和 CSA。