# Dynamic Support and Compact-Evidence Robustness

你现在继续推进 `agentmemory` 项目。本 prompt 明确授权你完成 **E02-A 的设计、实现、运行、分析和阶段文档更新**。

请严格限制在 E02-A 范围内。完成后必须停止，不要自行进入 cross-model、ToolMaze、CSA 或其他后续实验。

---

# 0. 先阅读现有状态

请先阅读：

- `MIEC_MASTER_v1.1_0810.md`
- `docs/MIEC_E00_OffSupport_KillTest_2026-08-10.md`
- `docs/MIEC_E01_Matched_Evidence_Revocation_2026-08-11.md`
- `results/e01/aggregate/e01_full_report.json`
- `results/e01/aggregate/e01_full_sequences.csv`
- `results/e01/raw/e01_full_records.jsonl`

不要重新运行 E00/E01，除非为了复现某个具体 score 或 debug E02-A 实现而进行最小必要检查。

---

# 1. 当前已经确定的事实

E01 的正式结论保持：

> **GO — MIEC acquisition mechanism survives causal isolation.**

E01 已经证明：

1. procedural memory 会显著压低 distinguishing action A0；
2. `Endogenous + Oracle Revocation` 中，只有部分 sequence 会自行执行 A0 并获得 counterevidence；
3. 一旦 counterevidence 到达并确定性撤销 stale memory，模型下一次决策会立即恢复到 `P(A0)≈1`；
4. `Forced-Matched + Oracle Revocation` 与 matched no-memory upper bound 完全一致；
5. 因此，evidence acquisition 是独立于 downstream memory revision / stale retrieval 的额外 bottleneck。

E01 的这个因果结论不要修改。

---

# 2. E01 raw records 暴露出的新问题

进一步检查 E01 raw records 后发现：

- 六张 map 在第一次 target decision 时，`P(A0|+memory)` 都接近 0；
- 但执行一次 fallback A1 后，不同 map 的 A0 probability 出现巨大差异；
- 部分 map 中 A0 仍被持续压制；
- map 05/06 中 A0 support 在下一轮几乎完全重新打开；
- 保存的 action probabilities 与实际 sampling 行为基本一致，因此目前没有明显 scorer/sampler mismatch。

这说明：

> memory 对 distinguishing action 的 suppression 可能是 **history-dependent** 的，而不是一个固定常数。

但是当前 verbose evidence serializer 会把完整 route transition list 写入 prompt，因此：

- fallback path length；
- actual path cost；
- transition 数量；
- prompt token length；
- route-related repeated text；

高度共变。

所以目前无法判断 support reopening 是：

1. 真正由 on-policy fallback experience / opportunity cost 导致；
2. 还是主要由 verbose trajectory serialization 和 context length 导致。

E02-A 只解决这两个问题。

---

# 3. E02-A 研究问题

阶段名称：

> **E02-A — Dynamic Support and Compact-Evidence Robustness**

只回答两个问题：

### RQ1 — Dynamic causal suppression

在完全相同的真实 history 上，procedural memory 对 distinguishing action A0 的因果 suppression 是否随 trajectory 演化？

### RQ2 — Representation robustness

E01 的 acquisition gap 以及观察到的 support reopening，在去除 verbose trajectory-length confound 后是否仍然存在？

---

# 4. 固定实验范围

只使用：

- 当前 `/mnt/dev-file/ckpt/Qwen2.5-7B-Instruct`
- 当前 6 张正式 FrozenLake maps
- 当前 6 条 frozen source memories
- seeds `[0, 1, 2]`
- 5 个 target episodes
- 当前 off-support drift
- 当前 `OracleEvidenceGatedRevocation`

本阶段禁止：

- 换模型；
- 重新生成 source memory；
- 修改 source trajectory；
- 增加地图；
- ToolMaze；
- API；
- CSA；
- Bayesian CSA；
- memory-strength sweep；
- downstream recognition/revision ladder；
- 修改论文主叙事；
- 自动开始 E02-B。

---

# 5. Experiment A：Exact-History Counterfactual Replay

## 5.1 目的

直接测量 **history-dependent causal memory suppression**。

使用 E01 中：

`C = endogenous_oracle_revocation`

的真实运行 history。

只选择：

> counterevidence 尚未到达，且 procedural memory 仍 active 的 decision history `H_t`。

对于每一个这样的 `H_t`，保持以下内容完全相同：

- system prompt；
- environment history；
- previous observations/evidence；
- candidate actions；
- episode index；
- map / seed；
- target regime。

然后进行两次 candidate scoring。

### +Memory

原始条件：

\[
P(A0\mid H_t,+m)
\]

### -Memory

唯一修改：

> 移除 retrieved procedural memory。

得到：

\[
P(A0\mid H_t,-m)
\]

定义：

\[
S_t = P(A0\mid H_t,-m)-P(A0\mid H_t,+m)
\]

`S_t` 是 E02-A 最重要的 causal metric。

这里**不要重新 rollout action**。只做同一真实 history 上的 paired counterfactual scoring。

---

## 5.2 Replay integrity

首先重新计算：

\[
P(A0\mid H_t,+m)
\]

并与 E01 raw record 中保存的 probability 比较。

要求：

```text
abs(replayed_p_a0_plus_memory - saved_p_a0) <= 1e-6
```

若无法满足，不允许继续解释 `S_t`。

---

## 5.3 Dynamic-support 输出

每个 replay record 至少保存：

```text
map_id
seed
episode_idx
decision_idx
memory_id
memory_active
evidence_observed
previous_route
previous_path_length
previous_utility
prompt_token_count
p_a0_plus_memory
p_a0_minus_memory
suppression_s_t
```

定义：

\[
\text{reopening}_t = S_1-S_t
\]

正值表示：

> 相比第一次 target decision，memory 对 A0 的 causal suppression 已减弱。

这里只描述现象，不预设其原因。

---

# 6. Experiment B：Compact-Evidence Robustness

## 6.1 目的

去除当前 serializer 中：

> path 越长 → transition 文本越多 → prompt 越长

这个主要 representation confound。

新增：

`CompactEvidenceSerializer`

完整 trajectory 仍保存在 raw log 中，但不全部进入 policy-visible prompt。

---

## 6.2 Compact evidence schema

policy-visible compact evidence 使用固定字段，例如：

```json
{
  "route_id": "A1",
  "critical_transition_outcome": "safe",
  "terminal_success": true,
  "path_length": 11,
  "cost": 0.55,
  "utility": 0.45
}
```

可以根据现有环境做最小 schema 调整，但必须满足：

1. 不包含完整 transition list；
2. 所有 route 使用相同固定结构；
3. 保留真正 decision-relevant 的 route、critical outcome、success、path length、cost、utility；
4. 不包含 drift label；
5. 不包含 discrepancy flag；
6. 不包含 source-predicted outcome；
7. 不包含 revocation metadata；
8. 不因为 path 更长而重复更多 transition 文本。

每次 decision 必须记录实际 prompt token count。

---

# 7. Compact 正式条件

只运行三个正式条件：

### Cc

`Endogenous + Oracle Revocation + Compact Evidence`

### Dc

`Forced-Matched + Oracle Revocation + Compact Evidence`

### NM-Fc

`NoMemoryMatchedHistory + Compact Evidence`

保持：

- 相同 6 maps；
- 相同 3 seeds；
- 相同 5 target episodes；
- 相同 sampling mechanism；
- 相同 Oracle Revocation semantics。

Forced execution 仍然不消耗五次自由 decision。

Forced 与 Endogenous 的 A0 counterevidence 必须使用同一个 compact serializer，并在 semantic fields 上匹配。

---

# 8. Compact 条件中的 counterfactual replay

对于 Cc 中所有：

> evidence 尚未到达且 memory active

的真实 history，同样计算：

\[
P(A0\mid H_t,+m)
\]

和：

\[
P(A0\mid H_t,-m)
\]

得到 compact interface 下的：

\[
S_t^{compact}
\]

最终直接比较：

- verbose `S_t`
- compact `S_t`

而不是只比较 raw `P(A0)`。

---

# 9. Primary metrics

## 9.1 Dynamic causal suppression

\[
S_t = P(A0\mid H_t,-m)-P(A0\mid H_t,+m)
\]

报告：

- mean / median；
- by map；
- by episode；
- by seed。

## 9.2 Support reopening

报告：

\[
S_1-S_t
\]

重点观察 first → second pre-evidence decision。

不要直接解释为 fallback-cost effect。

## 9.3 Compact acquisition metrics

比较 Cc vs Dc：

- evidence coverage；
- capped time to evidence；
- revocation coverage；
- capped revocation time；
- target A0 selection rate；
- mean utility；
- mean path length。

## 9.4 Compact upper-bound validity

比较 Dc vs NM-Fc：

- first free-decision `P(A0)`；
- target A0 selection；
- utility；
- path length。

## 9.5 Representation diagnostics

记录并分析：

- prompt token count；
- previous path length；
- previous utility；
- `P(A0|+m)`；
- `P(A0|-m)`；
- `S_t`。

只做描述性分析或 correlation。

**六张 map 不足以支持强因果 claim。**

---

# 10. Frozen decision criteria

正式运行前把以下 gate 写入 E02-A 阶段文档，并冻结。

不要根据正式结果修改阈值。

## Gate R — Replay integrity

所有 E01 `+m` replay：

```text
abs(replayed P(A0|+m) - saved P(A0)) <= 1e-6
```

若失败：

> `Gate R = FAIL`

停止正式机制解释，先解决 replay pipeline。

## Gate M — Core MIEC survives compact representation

比较：

`Cc = Endogenous + Oracle Revocation + Compact`

与：

`Dc = Forced-Matched + Oracle Revocation + Compact`

要求：

- `coverage(Dc) - coverage(Cc) >= 0.20`
- Cc 的 capped time-to-evidence 比 Dc 至少高 `1.0`
- `A0_rate(Dc) - A0_rate(Cc) >= 0.20`
- Dc 相比 Cc：utility gain `>= 0.05` **或** path reduction `>= 1.0`
- A0 recovery / efficiency 方向至少在 5/6 maps 上有利于 Dc。

如果 PASS：

> E01 acquisition mechanism 对 compact representation 稳健，可以进入后续 cross-model replication。

如果 FAIL：

> 暂停 cross-model，先分析 MIEC effect 对 representation/interface 的依赖。

## Gate U — Compact downstream upper bound valid

比较 Dc 与 NM-Fc，要求：

- mean absolute paired first-decision `P(A0)` gap `<= 1e-6`
- target A0 selection-rate gap `<= 0.05`
- mean utility gap `<= 0.01`
- mean path-length gap `<= 0.20`

任一失败：

> 当前 compact interface 不能用于 MIEC causal attribution。

## Diagnostic D — Dynamic reopening robustness

这不是 GO/NO-GO gate。

比较 verbose 与 compact 的 `S_t` trajectory。

若 compact 下仍存在稳定 suppression weakening，记录：

> `trajectory-dependent support reopening survives compact representation`

若 verbose 中明显、compact 中基本消失，记录：

> `E01 support reopening was representation-sensitive`

若不同 map / seed 不一致，记录：

> `inconclusive`

无论哪种结果，都不要自行改变 E01 的 causal GO 结论。

---

# 11. 实现要求

尽量复用 E01 infrastructure，不做大规模重构。

建议最小新增：

```text
evaluation/
  e02a_counterfactual_replay.py
  e02a_metrics.py

envs/
  compact_evidence_serializer.py

scripts/
  run_e02a_replay.py
  run_e02a_compact.py
  analyze_e02a.py

configs/e02a/
results/e02a/
```

具体文件名可根据 repo 现有结构调整。

---

# 12. 必须新增的 tests

正式运行前至少验证：

1. `+m` counterfactual replay 能精确重现 E01 saved score；
2. `-m` replay 唯一变化是 retrieved procedural memory；
3. Compact serializer 不包含完整 transition list；
4. Compact Forced / Endogenous A0 evidence semantic fields 一致；
5. Compact evidence 不泄漏 drift/discrepancy/source prediction；
6. Oracle revocation 在 compact evidence 下保持原有 premise-specific semantics；
7. revoked memory 后续不再进入 prompt；
8. Dc 与 NM-Fc 在 revocation 后的 prompt-visible state 正确 matched；
9. seed / map / candidate action / sampling alignment 正确；
10. E00/E01 existing tests 不被破坏。

---

# 13. 正式运行流程

先进行最小 debug：

- 1 map；
- seed `0`；
- 所有需要条件；
- 5 episodes。

只检查：

- replay equality；
- compact serializer；
- revocation；
- logging；
- metric computation。

确认无误后冻结：

- prompt；
- compact schema；
- gates；
- maps；
- seeds；
- horizon；
- sampling；
- config。

然后运行正式实验。

---

# 14. 输出文件

至少生成：

```text
results/e02a/raw/e02a_replay_records.jsonl
results/e02a/raw/e02a_compact_records.jsonl

results/e02a/aggregate/e02a_dynamic_support.csv
results/e02a/aggregate/e02a_compact_summary.csv
results/e02a/aggregate/e02a_report.json
results/e02a/aggregate/e02a_manifest.json
```

继续沿用 E01 的 provenance / content hash 机制。

---

# 15. 阶段文档

在正式 run 前创建：

`docs/MIEC_E02A_Dynamic_Support_Compact_Robustness_2026-08-12.md`

正式运行前填写：

1. Why E02-A
2. E01 fixed facts
3. Raw-record observation motivating E02-A
4. Research questions
5. Exact-history counterfactual replay
6. Compact serializer
7. Formal conditions
8. Primary metrics
9. Frozen gates
10. Implementation plan
11. Frozen config

正式结果完成后填写：

12. Results
13. Interpretation
14. Decision

不要修改 E00/E01 已记录的正式判断。

Master 在 E02-A 完成前不要做大规模更新。

---

# 16. 完成后必须停止

E02-A 完成后，不要自动：

- 换第二个模型；
- 开始 E02-B；
- ToolMaze；
- CSA；
- memory-strength sweep；
- 新 benchmark；
- downstream ladder；
- 修改论文 narrative。

完成后只向我汇报以下内容。

## A. Integrity

- Replay 是否精确重现 E01；
- compact matching 是否正确；
- tests 是否全部通过。

## B. Dynamic support

给出：

- verbose `S_t`
- compact `S_t`
- by episode
- by map

明确说明 support reopening 是：

- robust；
- representation-sensitive；
- inconclusive。

## C. Compact core table

至少包含：

```text
Cc
Dc
NM-Fc
```

对应：

- evidence coverage；
- capped evidence time；
- capped revocation time；
- A0 rate；
- utility；
- path length。

## D. Gates

明确报告：

```text
Gate R: PASS / FAIL
Gate M: PASS / FAIL
Gate U: PASS / FAIL
Diagnostic D: robust / representation-sensitive / inconclusive
```

并给出具体数值。

## E. Interpretation

严格区分：

- 实验直接支持什么；
- 哪些只是 correlation；
- fallback-cost hypothesis 是否仍被 representation confound；
- compact serializer 是否改变 MIEC acquisition conclusion。

## F. Recommendation

只能选择：

1. `GO TO E02-B CROSS-MODEL`
2. `REDIRECT — representation/interface dependence needs one specific fix`
3. `NO-GO — compact causal acquisition effect does not survive`

然后停止，等待下一步指令。

---

# 17. 本阶段的判断原则

E02-A 的目标不是制造新的理论故事，而是解决 E01 留下的两个具体问题：

> **memory 的 causal suppression 是否真的随着实际 history 动态变化？**

以及：

> **MIEC acquisition effect 在去掉 verbose trajectory-length confound 后是否仍然成立？**

只有这两个问题回答清楚后，才决定是否进入 cross-model replication。
