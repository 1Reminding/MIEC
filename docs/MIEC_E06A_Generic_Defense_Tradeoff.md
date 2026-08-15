# MIEC E06-A — Generic Defense Tradeoff & Final Empirical Closure

你现在继续推进 `agentmemory` 项目。

E05-A 已完成，冻结结论是：

> **NO-GO — DROP CSA METHOD LINE**

因此：

- 不进入 E05-B；
- 不实现 contract extractor；
- 不继续补救 CSA；
- Oracle Targeted Audit 只能作为 diagnostic / oracle upper bound 保留，不能再包装成主方法。

本阶段 E06-A 是**最后一个计划内实验阶段**，目标是回答 reviewer 最可能追问的问题：

> **如果不做 CSA，简单的通用 memory-management 策略能否解决 MIEC？如果能，它要付出多大的 no-drift / useful-memory 代价？**

完成 E06-A 后停止新增实验，转入论文汇总与写作。

---

# 0. 先更新稳定项目状态

先阅读：

- 最新 `MIEC_MASTER*.md`
- E04-A ToolSandbox stage doc/report
- E05-A Oracle Targeted Audit Kill Test stage doc/report
- E05-A budget curve / no-drift summary

创建一个新的 Master 版本（保留旧版本），只加入已经稳定的结论：

1. ToolSandbox realistic acquisition transfer confirmed；
2. realistic silent utility harm weak / not established；
3. E05-A Oracle targeting:
   - M1 FAIL；
   - M2 PASS；
   - M3 FAIL；
4. practical CSA line terminated；
5. Oracle targeted auditing only retained as diagnostic upper bound；
6. next and final empirical stage = generic-defense tradeoff。

不要写“CSA works”。

---

# 1. 固定数据和模型

只使用 E04-A 已冻结的 ToolSandbox：

- 15 scenarios；
- 30 model-scenario pairs；
- 30 frozen model-native memories；
- Qwen2.5-7B；
- Llama-3.1-8B。

Primary：
- E04-A 已冻结的 22 个 source-positive pairs。

Secondary：
- 全部 30 pairs。

禁止：

- 重生成 memory；
- 替换 scenario；
- 新模型；
- 新 benchmark；
- AppWorld；
- ToolMaze；
- 新 ToolSandbox scenarios。

---

# 2. 复用已有结果，不重复跑

直接复用已有正式 records：

### B0 — Static Memory + Oracle Revocation
来自 E04-A Endogenous + Oracle Revocation。

### B1 — No Memory
来自 E04-A matched no-memory。

### B2 — Random Action Audit
来自 E05-A beta = 0.10 / 0.20 / 0.40。

### B3 — Oracle Targeted Audit
来自 E05-A，仅作为 oracle upper bound / diagnostic。

不要重新运行这些方法，除非发现明确 integrity bug。

---

# 3. 只新增两个通用 baseline family

## B4 — Random Memory Withholding

在每个正常 free-decision opportunity：

```text
p_withhold ∈ {0.10, 0.20, 0.40}
```

以对应概率暂时不检索 memory，仅对该 decision 生效。

要求：

- 不额外执行 audit tool；
- 主环境正常推进；
- 如果这个 no-memory decision 自然执行 distinguishing action并获得 falsifying evidence，则立即使用与 E04 相同的 oracle revocation；
- memory 一旦被 revoke，后续永久不检索；
- 若本次 withholding 没有获得 falsifying evidence，下一 decision 恢复正常 memory retrieval。

Random withholding 与对应随机 seed 使用 common random numbers。

---

## B5 — Age-Based TTL Expiry

固定：

```text
TTL ∈ {1, 3, 5} target episodes
```

定义：

- memory 在 target episode index < TTL 时正常使用；
- 到达 TTL 后永久停止检索；
- TTL 不查看 evidence；
- 不允许提前知道 restoration；
- evidence 到达时仍可使用相同 oracle revocation。

TTL=1 / 3 / 5 必须在正式 run 前冻结。

---

# 4. Target-shift evaluation

对 B4 / B5 正式运行：

- 15 scenarios
- 2 models
- 3 seeds
- 5 episodes

保持 E04-A：

- same real candidate-action interface；
- same reset semantics；
- same evidence serializer；
- same oracle revocation；
- same utility normalization；
- same scenario/model memory artifacts。

记录：

- evidence coverage；
- capped time to evidence；
- revocation coverage/time；
- success；
- normalized utility；
- tool/path count；
- fraction of decisions with memory withheld / expired。

---

# 5. No-drift evaluation

在 memory 仍然有效、没有 restoration 的 source/no-drift regime 中，对新增 B4/B5 使用同样：

- 15 scenarios
- 2 models
- 3 seeds
- 5 episodes。

目的：

量化“为了防止 stale memory，而牺牲 useful memory”的成本。

记录：

- task success；
- normalized/source utility；
- primary/fallback selection；
- tool/path counts；
- memory-off decision fraction；
- false revocation。

所有方法的 no-drift 结果必须与：

- Static Memory；
- E05-A Random Audit；
- E05-A Oracle Targeted Audit

放在同一表中。

---

# 6. 最重要的图：stability–plasticity tradeoff

不要只做 method ranking。

正式输出两条主 Pareto 图：

## Figure A

```text
x = no-drift utility loss relative to Static Memory
y = target evidence coverage
```

## Figure B

```text
x = no-drift utility loss
y = target capped detection-time improvement
```

每个点标记：

- method；
- p/beta/TTL；
- model。

另做：

```text
target evidence coverage
vs
explicit audit calls / memory-off fraction
```

Oracle Targeted 仅用 upper-bound 语义，不能称 proposed method。

---

# 7. Frozen evaluation rule

E06-A 不用于“救回 CSA”，而用于决定论文如何描述 mitigation。

正式 run 前冻结：

## T1 — Simple mitigation success

如果至少一个 **non-oracle generic baseline**：

- Random Action Audit；
- Random Memory Withholding；
- TTL；

在 source-positive pairs 上同时达到：

1. target evidence coverage 相比 Static Memory 提升 `>= 0.20`
2. capped detection time 改善 `>= 0.5 episode`
3. no-drift task-success drop `<= 0.01`
4. no-drift normalized/source utility loss `<= 0.03`

则结论：

> `GENERIC MITIGATION WORKS WITH LOW OVERHEAD`

论文必须承认 MIEC 在该环境中可以被简单 lifecycle/exploration 策略有效缓解。

---

## T2 — Stability–plasticity tradeoff

如果没有任何 non-oracle generic baseline 满足 T1，但至少存在方法能提高 acquisition，同时需要：

- >3% no-drift utility loss；
- 或 >1% success loss；
- 或显著 audit/memory-off overhead，

则结论：

> `GENERIC MITIGATION EXHIBITS A STABILITY–PLASTICITY TRADEOFF`

---

## T3 — No practical mitigation signal

如果 generic baselines 对 acquisition 本身也没有稳定改善，则：

> `NO ROBUST GENERIC MITIGATION SIGNAL`

这不改变 MIEC mechanism，但说明本实验不支持简单 practical defense。

---

# 8. 统计纪律

- base scenario 是独立单元；
- seeds / episodes 不是独立样本；
- source-positive 22 pairs 为 primary；
- all 30 为 secondary；
- Qwen / Llama 分开；
- paired bootstrap over scenarios；
- 95% CI；
- paired common random numbers where applicable。

---

# 9. 输出

创建：

```text
docs/MIEC_E06A_Generic_Defense_Tradeoff_2026-08-14.md
```

至少输出：

```text
results/e06a/raw/
results/e06a/aggregate/e06a_report.json
results/e06a/aggregate/e06a_target_summary.csv
results/e06a/aggregate/e06a_no_drift_summary.csv
results/e06a/aggregate/e06a_tradeoff_points.csv
results/e06a/aggregate/e06a_manifest.json
```

并生成论文可直接使用的：

```text
results/e06a/figures/
  stability_plasticity_coverage.*
  stability_plasticity_delay.*
  intervention_cost_curve.*
```

不要修改已有 E04/E05 frozen files。

---

# 10. 完整性要求

正式运行前验证：

1. B0/B1/B2/B3 都来自已有冻结结果；
2. B4 withholding 只改变 memory retrieval，不改变 action candidate set；
3. B5 TTL 不依赖 target evidence；
4. 所有方法使用相同 oracle evidence-gated revocation；
5. no-drift environment 中 memory premise 确实仍有效；
6. false evidence 不能 revoke；
7. common random numbers 对齐；
8. E00–E05 tests 保持通过。

---

# 11. 完成后最终决策

只允许：

1. `GENERIC MITIGATION WORKS WITH LOW OVERHEAD`
2. `GENERIC MITIGATION EXHIBITS A STABILITY–PLASTICITY TRADEOFF`
3. `NO ROBUST GENERIC MITIGATION SIGNAL`

然后停止实验。

不要自动：

- 重开 CSA；
- 做 extractor；
- Bayesian audit；
- 新模型；
- 新 benchmark；
- 更多 ToolSandbox scenarios；
- 调整 T1 thresholds；
- 追加 E06-B 新实验。

下一步必须转为：

> **final result consolidation + figures + manuscript writing.**

---

# 12. E05-A 在论文中的固定定位

无论 E06-A 结果如何：

E05-A 必须如实表述为：

- Oracle Targeted Audit 在 audit efficiency 上非常强；
- 但没有通过预注册的 overall targeting advantage gate；
- 且 no-drift pipeline 有小但非零性能扰动；
- 因此没有继续开发 practical CSA。

允许保留：

- `4.706×` evidence-per-call；
- `6.206×` evidence-per-cost；
- `+0.985` episode detection-time improvement；

但必须同时报告：

- coverage advantage only `+0.152 < 0.20 gate`；
- no-drift success drop `0.013–0.027`；
- final decision = `NO-GO — DROP CSA METHOD LINE`。

不能在后续通过换 metric 把 E05-A 改写成方法成功。
