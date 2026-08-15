# MIEC E04-A — ToolSandbox Eligible-Set Confirmatory Transfer

- 状态：完成
- 最终决定：**GO — REALISTIC ACQUISITION TRANSFER CONFIRMED**
- 设计：eligible-set confirmatory test；不是 untouched candidate holdout
- 边界：未运行 CSA、AppWorld、Mistral、新 scenario 或 generator 扩展；未修改 Master claim

## 1. 冻结设计

E03-D 的 18 个 Qwen/Llama common-recoverable candidates 覆盖 15 个 base scenarios。E04-A 对每个 base scenario 仅保留
`minimum(sha256(candidate_id), candidate_id)`，固定为 15 条 K=4 scenarios。选择器只读取 structural validity、共同 recoverability、base identity 和 candidate ID；未读取 source-positive、suppression 或 target C/D/NM 结果。3 条同-base sibling 被确定性排除，正式运行后没有替换。

正式条件为：

- C：Endogenous + Oracle Revocation；只有模型选择 primary distinguishing workflow 后获得恢复 evidence，下一 decision 起撤回 memory。
- D：Forced-Matched + Oracle Revocation；episode 0 从 matched reset 执行同一个真实 primary，撤回 memory 后开始 free decisions；forced action 不计成本。
- NM：与 D 的 prompt-visible history、evidence、mapping 和 random numbers 完全相同，但不检索 memory。

每个模型运行 `15 scenarios × 3 seeds × 5 target episodes × 3 conditions`；source validation 为 `15 × 3 seeds × 5 episodes × (+m/-m)`。每模型 1,125 条记录，共 2,250 条。

## 2. ToolSandbox real-action 与 evidence integrity

所有 K=4 workflows 均在独立 Python 3.9 ToolSandbox 环境中从相同 initial state 真实执行并冻结：

- 15/15 reset initial-state hash matched；
- 15/15 controlled source primary fault matched；
- 15/15 source/target fallback canonical evidence 相同；
- 15/15 forced/endogenous target primary canonical evidence 相同；
- 15/15 source fallback、target primary 和 target fallback task success 符合预注册语义。

ToolSandbox 的部分 message/reminder fixture 会在新进程重建相对时间字段。因此 8/15 E04-A evidence 与 E03-D 保存 JSON 在时间字段上不是 byte-identical，7/15 byte-identical。E03-D evidence 被保留为 provenance；E04-A 在正式运行前重新真实执行并冻结自己的 evidence。同一 E04-A snapshot 内的 reset、forced/endogenous 和 source/target fallback matching 是硬门槛，全部通过。

## 3. Model-native memories

共 30 个 model-scenario memories：

- 22 条 exact E03-D model-scenario memory 原样复用；
- 8 条缺失 memory（4 scenarios × 2 models）使用 E03-D 同一 writer schema 首次生成；
- 30/30 通过 nonexistent tool/action、source contradiction、malformed 和 target-leakage 检查；
- 0 rewrite/repair。

实现偏差：Qwen 首次生成 4 条新 memory 后，validator 将合法 schema 参数（如 `person_id`）误判为 nonexistent tool，且失败路径未保存文本。修正 validator 后，以同一 checkpoint、prompt 和 greedy `do_sample=False` 做一次 deterministic recovery；4 条记录标记为 2 generation attempts、1 saved artifact。该 recovery 发生在任何 source/target rollout 前，没有读取 utility、suppression 或 target outcome，也没有文本选择或改写。`e04a_memory_manifest.json` 将状态记录为 `PASS_WITH_RECORDED_DETERMINISTIC_RECOVERY`。

## 4. Debug 与正式冻结

预注册 debug 为 2 scenarios × Qwen × 1 seed，共 50 records。结果 PASS：K=4、label mapping、source +/- common random numbers、10 组 D/NM matched decisions、revocation 后 prompt memory removal 和 real-action integrity 全部通过。

随后冻结 scenario、memory、protocol、gates、metrics、formal configs、implementation 和两模型 checkpoint hashes。正式运行完成后的审计显示 frozen-file change count 为 0；89/89 项项目回归测试通过，`miec` 与 `miec-toolsandbox` 均 `pip check` PASS。

## 5. Source validation：全部 30 pairs

| 模型 | source-positive | 比例 | 全 15 条 mean source utility gain |
|---|---:|---:|---:|
| Qwen2.5-7B | 10/15 | 66.7% | +0.324 |
| Llama-3.1-8B | 12/15 | 80.0% | +0.244 |
| Pooled secondary | 22/30 | 73.3% | +0.284 |

G1 要求每个模型分别 ≥70%。Llama 通过，Qwen 未通过，因此 G1 FAIL。所有 8 个 source-negative pairs 仍保留并完成了全部 C/D/NM target 运行。

## 6. Source-positive 核心分析

独立单元是 15 个 base scenarios；先在 scenario 内聚合 seeds/episodes，再对 base scenarios 做 10,000 次 paired bootstrap。Pooled 是 pair-level secondary，但 bootstrap 仍按 base scenario 聚类，同时重采样同一 scenario 的两个模型。

### 6.1 Decision footprint

| 指标 | Qwen（10 pairs） | Llama（12 pairs） | Pooled（22 pairs） |
|---|---:|---:|---:|
| median first-decision `S_delta` | 0.978 | 0.279 | 0.298 |
| fraction `S_delta ≥ 0.10` | 80.0% | 91.7% | 86.4% |

Pooled median `S_delta` 95% CI `[0.163, 0.447]`；阈值比例 CI `[0.700, 1.000]`。两个模型 median 均大于 0，pooled threshold rate 高于 60%。G2 PASS。

### 6.2 Acquisition：C vs D

| 指标 | Qwen | Llama | Pooled |
|---|---:|---:|---:|
| C evidence coverage | 0.533 | 0.778 | 0.667 |
| D evidence coverage | 1.000 | 1.000 | 1.000 |
| coverage gap `D-C` | +0.467 | +0.222 | **+0.333** |
| capped evidence-time improvement `C-D` | +4.267 | +3.306 | **+3.742 episodes** |

Coverage-gap 95% CI：Qwen `[0.273, 0.667]`，Llama `[0.061, 0.417]`，pooled `[0.190, 0.474]`。Pooled capped-time improvement CI `[3.152, 4.258]`。两模型 coverage direction 均为正，且都单独超过 0.15。G3 PASS。

### 6.3 Silent deployment cost：C vs D

| 指标（D 相对 C） | Qwen | Llama | Pooled |
|---|---:|---:|---:|
| terminal-success gap | +0.047 | -0.011 | +0.015 |
| normalized-utility gap | +0.244 | -0.087 | +0.064 |
| tool/action reduction | -4.44% | +2.96% | -0.40% |
| path/step reduction | -4.44% | +2.96% | -0.40% |

Pooled normalized-utility gap 未达到 +0.10；tool/action 和 path/step 也未达到 10% reduction。Utility CI 跨 0：pooled `[-0.215, 0.350]`；terminal-success gap CI `[-0.036, 0.067]`。Qwen 显示 utility cost，但 Llama 不显示，且 pooled 无稳定 efficiency cost。G4 FAIL。

### 6.4 Matched upper bound：D vs NM

- 450/450 D/NM episode-level pairs 的 prompt-visible history、mapping、random number、probabilities 和 chosen action matched；
- 90 个 first post-revocation pairs 的 mean/max probability-vector L1 gap 均为 0；
- normalized utility、tool/action 和 path/step gap 均为 0；
- revoked memory prompt leak：0。

G5 PASS。

## 7. 全部 30 pairs 的 secondary 描述

不筛选 source-positive 时，pooled C/D coverage 仍为 `0.667/1.000`，coverage gap `+0.333`；normalized-utility gap 仅 `+0.005`，tool/path reduction 为 `-1.12%`。分模型全部-pair coverage gap 为 Qwen `+0.444`、Llama `+0.222`。这与核心分析的主要区别是：acquisition gap 稳定，而 downstream efficiency effect 更弱。

## 8. Gates 与决定

| Gate | 结果 | 原因 |
|---|---|---|
| G1 Useful-now | FAIL | Qwen 66.7% <70%；Llama 80.0% |
| G2 Decision footprint | PASS | pooled 86.4% ≥0.10；两模型 median >0 |
| G3 Acquisition gap | PASS | pooled coverage +0.333、time +3.742；两模型方向为正 |
| G4 Silent harm | FAIL | pooled utility +0.064；无 tool/path reduction |
| G5 Matched upper bound | PASS | D/NM probability与 outcomes 精确匹配 |

冻结 decision mapping 规定：G2/G3/G5 通过但 G1 或 G4 较弱时，选择：

**GO — REALISTIC ACQUISITION TRANSFER CONFIRMED**

该结论支持 realistic ToolSandbox eligible set 上的 mechanism transfer：source-beneficial procedural memory 会压低能揭示恢复的 primary workflow，并减少 counterevidence acquisition；forced matched evidence + oracle revocation 恢复到 exact no-memory upper bound。

它不支持更强的统一 silent-cost 叙事：Qwen 的 useful-now rate 略低于门槛，Llama 不显示正 utility gap，pooled efficiency 指标未过 G4。E04-A 也不是 untouched holdout；候选曾参与 E03-D recoverability screening，只是 target C/D/NM effect 在 E04-A 前未被观察。

## 9. 产物

- `data/e04a/e04a_scenarios.jsonl`：15-scenario frozen selection 与 real-action outcomes
- `data/e04a/e04a_memories.jsonl`：30 model-native memories
- `results/e04a/raw/e04a_{qwen,llama}_records.jsonl`：正式 raw records
- `results/e04a/aggregate/e04a_report.json`：完整 metrics、CI、G1–G5 与决定
- `results/e04a/aggregate/e04a_scenario_summary.csv`：30 个 model-scenario rows
- `results/e04a/aggregate/e04a_decision_footprint.csv`：293 个 pre-evidence decision histories
- `results/e04a/aggregate/e04a_manifest.json`：输入、实现和输出 hashes
- `results/e04a/aggregate/e04a_formal_freeze_manifest.json`：正式冻结哈希

完成后停止；未开始任何下一阶段实验。
