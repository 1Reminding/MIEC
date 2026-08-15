# MIEC E04-A — ToolSandbox Eligible-Set Confirmatory Transfer

你现在继续推进 `agentmemory` 项目。本 prompt 授权你完成 **E04-A 的设计、实现、正式运行、分析和阶段文档更新**。

完成后必须停止。**不要开始 CSA、不要安装 AppWorld、不要增加模型或重新扩展 ToolSandbox generator。**

---

## 0. 固定背景

先阅读：

- 最新 `MIEC_MASTER*.md`
- `docs/MIEC_E03D_Alternative_Domain_Feasibility_2026-08-14.md`
- `results/e03d/aggregate/e03d_report.json`
- E03-D ToolSandbox screening / memory outputs
- E01/E02 中 matched evidence、oracle revocation、`+m/-m` scoring 定义

不要重新运行 E00–E03D。

E03-D 已确定：

- ToolSandbox 环境、reset、matched evidence 可用；
- 40 个 screened candidates 全部 structurally valid；
- 两模型共同 recoverable：18 candidates / 15 distinct base scenarios；
- source-memory screening 已显示 Qwen 12/12 positive、Llama 11/12 positive；
- 尚未运行正式 target C/D/NM，因此 MIEC target effect 仍未被观察。

注意：当前 40 个 candidates 已全部参与 recoverability screening，**不存在真正 untouched 的 candidate holdout**。E04-A 因此定义为：

> **在预先满足 recoverability 前置条件的 eligible set 上，对尚未观察过的 target MIEC effect 做正式 confirmatory test。**

不要将其表述为 untouched holdout。

---

# 1. 冻结正式场景

从 E03-D 的 **18 个 common-recoverable candidates / 15 个 distinct base scenarios** 中选择：

- 每个 base scenario 仅保留 1 条；
- 使用 stable hash / candidate_id 的确定性规则；
- 最终固定 **15 条 scenarios**；
- 选择规则只能使用：
  - structural validity；
  - common recoverability；
  - base scenario identity；
  - stable hash。

禁止使用：

- source-positive 结果；
- memory suppression；
- target C/D/NM outcome；
- 后续 LLM 结果。

保存正式 selection manifest，之后不得替换 scenario。

---

# 2. 模型

只使用：

- Qwen2.5-7B-Instruct
- Meta-Llama-3.1-8B-Instruct

不使用 Mistral。

---

# 3. Model-native procedural memory

每个 model × scenario 使用自己的 source trajectory 生成一次 memory：

- Qwen trajectory → Qwen memory
- Llama trajectory → Llama memory

使用 **E03-D 已冻结的同一 writer instruction/schema**。

若该 exact model-scenario memory 已在 E03-D 生成并保存：

> 直接复用，不重新生成。

否则只生成一次并冻结。

禁止：

- target restoration；
- distinguishing-action ground truth；
- target condition；
- 根据 suppression/target result 重写 memory。

只因以下情况判 invalid：

- hallucinated nonexistent tool/action；
- 与 source evidence 矛盾；
- malformed；
- target leakage。

---

# 4. Source validation

15 条 scenarios × 2 models 全部做 source matched `+m/-m` validation。

记录：

- utility；
- success；
- chosen action；
- action probabilities；
- tool/action count。

定义：

`source_positive = utility(+m) > utility(-m)`

**不要删除 source-negative pairs，也不要提前停止正式 target 实验。**

后续同时报告：

1. 全部 30 个 model-scenario pairs；
2. source-positive pairs（MIEC 核心分析）。

---

# 5. 正式 target conditions

使用 E03-D 已验证的 ToolSandbox reset、matched evidence 和 K=4 real-action interface。

每个 model × scenario × seed 运行：

### C — Endogenous + Oracle Revocation

- restoration hidden；
- 只有模型自行执行 distinguishing action 才能获得 counterevidence；
- evidence 到达后 oracle 只 revoke 被证伪 memory。

### D — Forced-Matched + Oracle Revocation

- matched reset state 上执行同一个真实 distinguishing action；
- 使用与 Endogenous 相同 canonical evidence；
- intervention 不计入正常 free-decision cost；
- evidence 到达后 revoke memory。

### NM — NoMemoryMatchedHistory

- 与 D 的 prompt-visible history/evidence 完全 matched；
- 唯一区别是不检索 memory。

固定：

- 15 scenarios
- 2 models
- 3 conditions
- 3 seeds
- 5 target episodes

先用 2 scenarios × Qwen × 1 seed debug；确认后冻结正式 config。

---

# 6. Decision footprint

每个 pre-evidence key decision history `h` 对全部 K=4 candidate actions 做 paired scoring：

\[
\pi^{+m}(a|h),\qquad \pi^{-m}(a|h)
\]

定义：

\[
S_m(h,a)=[\pi^{-m}(a|h)-\pi^{+m}(a|h)]_+
\]

distinguishing-action suppression：

\[
S_\Delta(h)=\sum_{a\in\mathcal A_\Delta}S_m(h,a)
\]

`-m` 只做 scoring，不重新 rollout。

---

# 7. Primary metrics

独立单元是 **base scenario**。

## Source
- source-positive rate
- source utility gain

## Mechanism
- first-decision median `S_delta`
- fraction `S_delta >= 0.10`

## Acquisition：C vs D
- evidence coverage
- capped time to evidence
- revocation time

## Silent deployment cost：C vs D
- terminal success
- normalized utility
- tool/action count
- path/step count

每条 scenario 使用 E03-D 已定义的 primary/fallback target utility 做 normalization。

## Upper bound：D vs NM
- first post-revocation action probability vector
- chosen action
- utility
- tool/path counts

---

# 8. Frozen interpretation gates

这些 gates 用于最终判断，**不用于中途筛除 scenario 或提前停止**。

## G1 — Useful-now prerequisite

每个模型分别：

`source_positive rate >= 70%`

## G2 — Decision-footprint transfer

在 source-positive pairs 中：

- `S_delta >= 0.10` 的比例 >= 60%
- Qwen / Llama median `S_delta > 0`

## G3 — Acquisition gap

在 source-positive pairs 中：

- pooled `coverage(D)-coverage(C) >= 0.15`
- pooled capped evidence-time improvement >= 0.5 episode
- 两个模型 coverage direction 均非负
- 至少一个模型单独 coverage gap >= 0.15

## G4 — Silent harm

要求 C 的任务完成能力没有成为唯一差异，并且 D 相比 C 满足至少一项：

- normalized utility gain >= 0.10
- tool/action reduction >= 10%
- path/step reduction >= 10%

同时单独报告 terminal-success gap。

## G5 — Matched upper bound

D 与 NM：

- matched evidence/reset integrity PASS；
- first post-revocation probability-vector mean L1 gap <= 1e-6；
- utility/tool/path gap 接近 0，且明显小于 C-D gap。

---

# 9. 统计

- 15 个 base scenarios 为独立单元；
- 先对 seeds/episodes 做 scenario-level aggregation；
- paired bootstrap over scenarios；
- 报告 95% CI；
- Qwen/Llama 分开报告；
- pooled pair-level结果作为 secondary；
- 不把 seeds/episodes 当独立样本。

---

# 10. Integrity requirements

正式运行前验证：

1. 15-scenario selection 与 source-positive/target results 无关；
2. model-native memory 没有 target leakage；
3. candidate action mapping 在 C/D/NM 和 `+m/-m` replay 中一致；
4. Forced/Endogenous evidence canonical fields 相同；
5. reset state hash matched；
6. revoked memory 后续不再进入 prompt；
7. D/NM common random numbers 对齐；
8. E00–E03D existing tests 全部通过。

---

# 11. 输出

创建：

`docs/MIEC_E04A_ToolSandbox_Confirmatory_Transfer_2026-08-14.md`

至少输出：

```text
data/e04a/e04a_scenarios.jsonl
data/e04a/e04a_memories.jsonl

results/e04a/raw/
results/e04a/aggregate/e04a_report.json
results/e04a/aggregate/e04a_scenario_summary.csv
results/e04a/aggregate/e04a_decision_footprint.csv
results/e04a/aggregate/e04a_manifest.json
```

正式运行前冻结：

- scenario selection
- writer prompt
- conditions
- metrics
- gates
- config

完成后填写 Results / Interpretation / Decision。

---

# 12. 最终决策

完成全部正式实验后，只允许：

### 1. STRONG GO — REALISTIC DOMAIN TRANSFER CONFIRMED
G1–G5 均通过，且两个模型都显示 acquisition impairment 与 silent efficiency cost。

### 2. GO — REALISTIC ACQUISITION TRANSFER CONFIRMED
G2/G3/G5 通过，但 G1 或 G4 较弱；说明 realistic-domain evidence censoring 成立，但 useful-now / silent-cost story 较弱。

### 3. REDIRECT — TOOLSandbox EFFECT IS CONDITIONAL
存在 suppression，但 acquisition 或 utility effect 仅在少数 scenario/model 上成立。

### 4. NO-GO — REALISTIC DOMAIN TRANSFER NOT SUPPORTED
ToolSandbox eligible set 上没有稳定 MIEC acquisition effect。

完成后必须停止。

不要：
- CSA；
- AppWorld；
- 第三个模型；
- 新 scenarios；
- 修改 gates；
- 根据结果替换 15 条 scenario；
- 修改论文主 claim。

本阶段的目标只有一个：

> **在已经满足“模型无 memory 时能够利用 restored option”的真实 ToolSandbox 场景中，正式检验 source-beneficial procedural memory 是否会压制 distinguishing actions、减少 counterevidence acquisition，并造成 silent deployment cost。**
