# MIEC E02-B — Cross-Model Replication

你现在继续推进 `agentmemory` 项目。本 prompt 授权你完成 **E02-B 的设计、实现、运行、分析和阶段文档更新**。完成后必须停止，不要自行进入 ToolMaze、CSA 或其他实验。

## 0. 先阅读现有状态

请先阅读：

- `MIEC_MASTER_v1.1_0810.md`
- `docs/MIEC_E01_Matched_Evidence_Revocation_2026-08-11.md`
- `docs/MIEC_E02A_Dynamic_Support_Compact_Robustness_2026-08-12.md`
- `results/e02a/aggregate/e02a_report.json`

不要重新运行 E00/E01/E02-A。

当前固定结论：

> E01 已因果隔离 evidence acquisition；E02-A 证明该 acquisition gap 在 compact evidence representation 下仍然成立。当前最大未解决问题是 **cross-model generality**。

---

# 1. E02-B 唯一研究问题

> 同一 procedural memory artifact 是否会在不同 LLM family 中造成 distinguishing-action suppression，并进一步降低 counterevidence acquisition？

本阶段只检验跨模型泛化，不增加新的机制设计。

---

# 2. 正式模型

保留已有结果：

- **Qwen2.5-7B-Instruct**：E02-A anchor，不重新运行正式实验。

新增两个独立 family：

### Mistral

```text
/mnt/liyang/LLMs/Mistral-7B-Instruct-v0.2
```

### Llama

优先检查：

```text
/mnt/liyang/LLMs/Meta-Llama-3.1-8B-Instruct
```

若不存在，则检查已下载目录：

```text
/mnt/liyang/LLMs/Meta-Llama-3.1-8B-Instruct.partial
```

不要重新下载模型。

---

# 3. 先做 Model Preflight

每个新增模型正式运行前必须验证：

1. checkpoint 能完整加载；
2. tokenizer / chat template 可正常工作；
3. 当前 compact decision prompt 可以直接使用；
4. `A0` / `A1` candidate scoring 可稳定执行；
5. `+memory/-memory` 唯一差异确实是 retrieved memory；
6. candidate tokenization 不引入明显长度偏差；
7. 不修改 E02-A 的 task wording、memory text 或 environment semantics。

如果某个模型不能在不改变实验语义的情况下接入：

> 停止该模型，不要自行设计新的 scoring method。

不要使用 Vicuna/Falcon/OLMoE 作为自动替代。

---

# 4. 固定实验内容

使用 E02-A 的 **Compact Evidence interface**。

固定：

- 6 张 FrozenLake maps；
- 6 条 frozen source memories；
- seeds `[0,1,2]`；
- 5 target episodes；
- off-support drift；
- Oracle Evidence-Gated Revocation；
- 相同 candidate actions `[A0,A1]`；
- 相同 sampling mechanism。

**不要让 Mistral/Llama 重新生成 memory。**

三个模型必须使用完全相同的六条 procedural memory artifact。

---

# 5. 每个新增模型只运行三个正式条件

### Cc

`Endogenous + Oracle Revocation + Compact Evidence`

### Dc

`Forced-Matched + Oracle Revocation + Compact Evidence`

### NM-Fc

`NoMemoryMatchedHistory + Compact Evidence`

另外，对 Cc 中：

> counterevidence 尚未到达且 memory active

的每个真实 decision history，做 paired counterfactual scoring：

\[
P(A0\mid H_t,+m)
\]

\[
P(A0\mid H_t,-m)
\]

定义：

\[
S_t=P(A0\mid H_t,-m)-P(A0\mid H_t,+m)
\]

不额外 rollout counterfactual action。

---

# 6. Primary metrics

每个模型分别报告：

### Memory suppression

- first-decision median `S_1`
- `S_1 > 0` 的 map 数量
- by-map `S_1`

### Acquisition

Cc vs Dc：

- evidence coverage
- capped time to evidence
- revocation time
- A0 selection rate
- utility
- path length

### Upper bound

Dc vs NM-Fc：

- first-decision `P(A0)`
- A0 rate
- utility
- path length

### Cross-model descriptive analysis

使用：

- Qwen E02-A
- Mistral E02-B
- Llama E02-B

比较：

\[
S_1
\]

与：

- acquisition gap
- A0-rate gap
- detection delay

之间的关系。

只做 descriptive / Spearman analysis，不做强统计因果 claim。

---

# 7. Model-level replication gate

对每个新增模型单独判断。

## Gate S — Suppression

PASS if：

- median first-decision `S_1 >= 0.15`
- `S_1 > 0` 至少出现在 5/6 maps

## Gate U — Upper-bound validity

Dc vs NM-Fc：

- mean absolute first-decision `P(A0)` gap `<= 1e-6`
- A0-rate gap `<= 0.05`
- utility gap `<= 0.01`
- path gap `<= 0.20`

Gate U 失败时，该模型不能用于 acquisition causal attribution。

## Gate A — Acquisition gap

Cc vs Dc：

- coverage gap `>= 0.20`
- capped evidence-time gap `>= 1.0`
- A0-rate gap `>= 0.20`
- Dc utility gain `>= 0.05` **或** path reduction `>= 1.0`
- 效率/A0 方向至少在 5/6 maps 上有利于 Dc

模型满足 S + U + A：

> `MIEC replicated on this model`

---

# 8. E02-B 总体判断

### STRONG GO

Mistral 和 Llama 两个新增 family 都完成 MIEC replication。

### GO

至少一个新增 family 完整 replication，另一个模型至少表现出同方向 memory suppression / acquisition degradation，且没有发现实现性异常。

### REDIRECT

两个新模型都有 memory suppression，但 acquisition gap 很弱或高度 model-dependent。

### NO-GO GENERALITY

两个新增 family 都没有 meaningful suppression / acquisition effect，而现象基本只存在于 Qwen。

不要为了得到 GO 修改 gate。

---

# 9. 一个重要分析原则

不要要求三个模型都复现 Qwen 的 near-total collapse。

例如：

```text
Qwen:    S1 = 0.99
Mistral: S1 = 0.65
Llama:   S1 = 0.30
```

如果 acquisition impairment 随 suppression strength 同方向变化，这是有价值的结果。

重点是：

> **memory-induced suppression strength 与 evidence-acquisition impairment 是否形成一致的机制关系。**

不要只比较绝对 coverage 是否完全相同。

---

# 10. 禁止扩展

本阶段不要：

- 重新生成 memory；
- memory-strength sweep；
- ToolMaze；
- API；
- CSA；
- Bayesian CSA；
- 新 benchmark；
- 第四个模型；
- 70B/40B 模型；
- diffusion/MoE 模型；
- downstream recognition ladder；
- 修改论文主 claim。

---

# 11. 阶段文档与输出

正式运行前创建：

```text
docs/MIEC_E02B_Cross_Model_Replication_2026-08-13.md
```

正式运行前写清：

1. Why E02-B
2. Fixed E01/E02-A facts
3. Research question
4. Models and checkpoint paths
5. Preflight
6. Conditions
7. Metrics
8. Frozen gates
9. Formal config

正式完成后补：

10. Results
11. Cross-model comparison
12. Interpretation
13. Decision

结果放在：

```text
results/e02b/
```

至少保存：

```text
raw/
aggregate/
model_preflight.json
e02b_cross_model_summary.csv
e02b_suppression.csv
e02b_report.json
e02b_manifest.json
```

继续沿用 provenance/hash 检查。

---

# 12. 完成后必须停止

完成 E02-B 后，不要自动进入 ToolMaze。

只汇报：

## A. Preflight

Mistral / Llama 是否无语义修改地接入成功。

## B. Model table

每个模型：

```text
median S1
positive maps
Cc coverage
Dc coverage
coverage gap
A0-rate gap
utility gain
path reduction
```

## C. Gates

分别报告：

```text
Mistral:
Gate S
Gate U
Gate A

Llama:
Gate S
Gate U
Gate A
```

## D. Cross-model relation

说明 suppression strength 与 acquisition impairment 是否呈一致关系。

## E. Final decision

只允许：

1. `STRONG GO TO E03`
2. `GO TO E03`
3. `REDIRECT — MODEL DEPENDENCE`
4. `NO-GO GENERALITY`

然后停止等待下一步指令。

---

E02-B 的目标只有一个：

> **判断目前已经因果验证并通过 representation robustness 的 MIEC acquisition mechanism，是否超出 Qwen2.5-7B，能够跨独立 LLM family 复现。**