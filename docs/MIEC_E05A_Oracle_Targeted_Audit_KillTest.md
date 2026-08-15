# MIEC E05-A — Oracle Targeted Audit Kill Test

你现在继续推进 `agentmemory` 项目。本 prompt 授权你完成 **E05-A 的设计、实现、正式运行、分析和阶段文档更新**。

本阶段开始进入方法线，但只验证 **targeted auditing 是否值得继续**。完成后必须停止。

**不要实现完整 CSA、不要训练/抽取 falsification contract、不要增加 benchmark 或模型。**

---

## 0. 固定背景

先阅读：

- 最新 `MIEC_MASTER*.md`
- `docs/MIEC_E04A_ToolSandbox_Confirmatory_Transfer_2026-08-14.md`
- `results/e04a/aggregate/e04a_report.json`
- `data/e04a/e04a_scenarios.jsonl`
- `data/e04a/e04a_memories.jsonl`

不要重新运行 E00–E04A。

E04-A 已确定：

- realistic ToolSandbox distinguishing-action suppression：成立；
- realistic counterevidence acquisition impairment：成立；
- D/NM matched upper bound：成立；
- stable silent utility harm：较弱；
- source-positive：Qwen 10/15，Llama 12/15。

因此本阶段不再验证 MIEC 是否存在，只回答：

> **如果我们已知一条 memory 的正确 falsification action，定向 audit 是否比相同 audit 机会下的随机 action audit 更高效地恢复 counterevidence？**

如果答案是否定的，停止 CSA 方法线。

---

# 1. 固定数据和模型

只使用 E04-A 已冻结的：

- 15 ToolSandbox scenarios；
- 30 model-scenario pairs；
- 30 model-native memories；
- Qwen2.5-7B；
- Llama-3.1-8B。

不得：

- 重生成 memory；
- 替换 scenario；
- 删除 E04-A 中表现不好的 pair。

Primary analysis：

> E04-A 已冻结的 22 个 `source_positive` model-scenario pairs。

Secondary：

> 全部 30 pairs。

Qwen 首次未落盘后 deterministic recovery 的 4 条 memory 直接沿用，不再生成。

---

# 2. Oracle falsification contract

本阶段使用环境 ground truth 构造 **Oracle Contract**，只包含：

```text
memory_id
decision_premise
candidate_actions
distinguishing_actions
falsifying_outcome
audit_action_cost
```

Oracle Contract 只能用于选择 audit action和判断 audit evidence 是否 falsify memory。

它不能：

- 选择正常任务 action；
- 告诉 Agent 最优 workflow；
- 修改 target task；
- 直接提高 action probability。

若多个 distinguishing actions 都可证伪，Oracle Targeted Audit 选择 **最低 audit cost** 的一个；tie 用稳定 hash 决定。

---

# 3. Audit semantics

每个 target episode 的正常自由决策前，先根据共同 audit opportunity 决定是否 audit。

固定 audit rate：

```text
beta ∈ {0.10, 0.20, 0.40}
```

对同一：

```text
scenario × model × seed × beta × episode
```

Random Audit 与 Oracle Targeted Audit 使用**相同的 audit-opportunity random number**。

若本 episode 触发 audit：

### Random Action Audit

从当前真实 candidate actions 中 uniform random 选择一个 action。

### Oracle Targeted Audit

从 Oracle Contract 的 distinguishing actions 中选择最低成本 action。

两者都：

1. 在 matched cloned/reset sandbox 中执行真实 action；
2. 使用 E04-A canonical evidence serializer；
3. audit 不改变主任务 world state；
4. audit call 计入额外 audit cost；
5. 若 evidence 直接 falsify memory，则立即 oracle revoke；
6. revocation 后再进行本 episode 的正常自由 decision。

若未触发 audit，则正常执行。

---

# 4. 正式方法

只比较三个方法：

### M0 — No Audit

E04-A 的 Endogenous + Oracle Revocation 语义。

### M1 — Random Action Audit

`beta = 0.10 / 0.20 / 0.40`

### M2 — Oracle Targeted Audit

`beta = 0.10 / 0.20 / 0.40`

不要加入：

- periodic revalidation；
- TTL；
- random memory withholding；
- learned CSA；
- Bayesian IG。

这些只有 Oracle targeting 通过后再做。

---

# 5. 正式规模

Target-shift 条件：

- 15 scenarios
- 2 models
- 3 seeds
- 5 target episodes
- M0 + M1×3 beta + M2×3 beta

先 debug：

- 2 scenarios
- Qwen
- beta=0.20
- 1 seed

确认后冻结正式 config。

---

# 6. No-drift overhead control

只使用最大审计强度：

```text
beta = 0.40
```

在 **memory 仍然有效、没有 target restoration** 的环境中运行：

- Random Action Audit
- Oracle Targeted Audit

同样：

- 15 scenarios
- 2 models
- 3 seeds
- 5 episodes

目的只测：

- false revocation；
- unnecessary audit calls；
- audit environment cost；
- 正常任务 success / utility 是否被 audit pipeline 破坏。

不需要对 no-drift 再 sweep 三个 beta。

---

# 7. Primary metrics

独立单元仍是 **model-scenario pair / base scenario aggregation**，不是 episode。

在 source-positive pairs 上主要报告：

## Acquisition

- evidence coverage within H=5
- capped time to counterevidence
- revocation coverage/time

## Audit efficiency

- extra audit calls
- total audit environment cost
- evidence acquisitions per audit call
- evidence acquisitions per unit audit cost
- mean audit calls before first counterevidence

## Cost-effectiveness curve

对 beta：

```text
0.10 / 0.20 / 0.40
```

报告：

```text
evidence coverage vs mean audit calls
evidence coverage vs mean audit cost
detection delay vs mean audit calls
```

## Task performance（secondary）

- success
- normalized utility
- tool/path counts

ToolSandbox utility **不是方法 PASS/FAIL 的 primary gate**。

---

# 8. Frozen method gates

正式运行前写入阶段文档并冻结。

## M1 — Targeting advantage

以 `beta=0.20` 为 primary operating point。

在 source-positive pairs：

- `coverage(Targeted) - coverage(Random) >= 0.20`
- Targeted capped time-to-evidence 至少改善 `0.5` episode
- Qwen / Llama 两模型方向均不劣于 Random

否则：

> `FAIL — no meaningful targeting advantage`

---

## M2 — Audit efficiency

跨三个 beta 的 pooled curve 上，至少满足一项：

- Targeted 的 `evidence acquisitions per audit call` >= Random 的 `1.5×`
- 或 Targeted 达到 `>=80%` evidence coverage 时所需 mean audit calls <= Random 的 `60%`

同时按 audit environment cost 报告同方向结果。

若只在 call-count 上占优、但实际 audit cost 明显更高，必须标记为 conditional。

---

## M3 — No-drift safety

在 no-drift、beta=0.40：

- false revocation = 0
- audit pipeline 不降低正常 task success
- 除显式 audit cost 外，正常 free-decision behavior 不应系统性变化

额外 audit cost必须完整报告，不允许忽略。

---

# 9. 统计

- scenario 是主要独立单元；
- model 分开报告；
- source-positive pairs 为 primary；
- 全部 30 pairs 为 secondary；
- paired bootstrap over scenarios；
- 95% CI；
- Random / Targeted 必须使用 common audit opportunities；
- 不把 episode 当独立样本。

---

# 10. Integrity checks

正式运行前至少验证：

1. Oracle Contract 来自 frozen environment ground truth；
2. Oracle Contract 不进入正常 decision prompt；
3. Random/Targeted audit opportunity 完全 matched；
4. Random action 真正 uniform over current candidate set；
5. Targeted 只选择 contract distinguishing action；
6. audit 使用 clone/reset sandbox，不改变主任务 state；
7. audit evidence 与自然执行相同 serializer；
8. false/non-falsifying evidence 不 revoke；
9. revoked memory 后续不进入 prompt；
10. E00–E04A tests 全部保持通过。

---

# 11. 输出

创建：

```text
docs/MIEC_E05A_Oracle_Targeted_Audit_KillTest_2026-08-14.md
```

至少输出：

```text
data/e05a/e05a_oracle_contracts.jsonl

results/e05a/raw/
results/e05a/aggregate/e05a_report.json
results/e05a/aggregate/e05a_method_summary.csv
results/e05a/aggregate/e05a_budget_curve.csv
results/e05a/aggregate/e05a_no_drift_summary.csv
results/e05a/aggregate/e05a_manifest.json
```

正式 run 前冻结：

- Oracle Contract；
- beta；
- methods；
- gates；
- config。

---

# 12. 阶段决策

完成后只允许：

### 1. GO TO E05-B — TARGETED AUDITING VALIDATED

M1、M2、M3 全通过。

下一阶段才开始：

> extracted falsification contract + simple practical CSA。

### 2. CONDITIONAL GO — TARGETING WORKS BUT COST/SCOPE LIMITS EXIST

M1 通过，但 M2 或 M3 有明确限制。

不要直接进入复杂 CSA，先汇报具体限制。

### 3. NO-GO — DROP CSA METHOD LINE

M1 失败，或 targeted auditing 在相同机会下不优于 random。

此时停止方法线，不通过增加模块掩盖失败。

---

# 13. 完成后必须停止

不要自动：

- 实现 contract extractor；
- 调 API；
- Bayesian CSA；
- TTL/periodic baselines；
- 新模型；
- 新 benchmark；
- 扩 scenario；
- 修改论文主 claim。

只汇报：

## A. Oracle contract integrity

## B. beta=0.20 primary comparison
- Random vs Targeted coverage
- detection time
- audit calls/cost

## C. Full budget curve

## D. No-drift overhead

## E. M1/M2/M3

## F. Final decision

然后停止等待下一步。

---

本阶段是一个真正的 **方法 kill test**：

> **先证明“知道该验证什么时，定向验证确实比随机探索更有效”；只有这个结论成立，才值得投入下一步去解决“如何自动知道该验证什么”。**
