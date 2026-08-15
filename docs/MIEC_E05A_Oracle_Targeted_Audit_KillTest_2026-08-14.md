# MIEC E05-A — Oracle Targeted Audit Kill Test

- 状态：完成
- 最终决定：**NO-GO — DROP CSA METHOD LINE**
- 停止边界：未实现 contract extractor、learned/full CSA、Bayesian audit、TTL/periodic baseline、新模型、新 benchmark 或新 scenario；未修改 Master claim。

## 1. 冻结设计

严格复用 E04-A 的 15 个 ToolSandbox scenarios、30 条 model-native memories、Qwen2.5-7B、Llama-3.1-8B 和 source-positive 标记；没有重生成、替换或删除 pair。Primary 为冻结的 22 个 source-positive model-scenario pairs（Qwen 10、Llama 12），secondary 为全部 30 pairs。

Oracle Contract 共 30 条，每条只含 `memory_id`、`decision_premise`、`candidate_actions`、`distinguishing_actions`、`falsifying_outcome`、`audit_action_cost`。Contract 只参与 audit action 选择与 evidence 判定，从未进入正常 decision prompt。

正式 target-shift 方法为 No Audit、Random Action Audit 和 Oracle Targeted Audit；审计率 `beta={0.10,0.20,0.40}`。Random 与 Targeted 在同一 model/scenario/seed/beta/episode 使用完全相同的 audit-opportunity random number。Random 在 K=4 当前动作集均匀抽取；Targeted 选择最低成本 distinguishing action（本数据中均为 primary）。memory 撤回后停止审计。

Audit outcome 使用 E04-A 已从 matched cloned/reset ToolSandbox 真实执行并冻结的 action outcome 做确定性 replay，沿用相同 canonical serializer；audit observation 在自由决策前进入 history，但 cloned audit 不改变主 world。精确匹配 contract falsifying outcome 时立即撤回 memory，再做本 episode 自由决策。No-drift 在 source regime、`beta=0.40` 运行 Random/Targeted；每次自由决策另算同一 pre-audit history 下的 no-audit shadow，作为 pipeline behavior 对照。

Debug 为 2 scenarios × Qwen × 1 seed × 5 episodes、`beta=0.20`，共 50 records，PASS 后冻结 contract、beta、methods、gates、统计口径、实现、formal configs 与两个 checkpoint hashes。正式数据为每模型 2,025 records：target-shift 1,575、no-drift 450；合计 4,050。

## 2. Oracle contract 与运行完整性

- 30/30 contracts 来自 frozen E04-A environment ground truth，字段严格受限；source primary failure 不匹配 target falsifier。
- 15/15 scenarios 的 E04-A reset、真实 action、forced/endogenous evidence 与 serializer checks 保持 PASS。
- 两模型 formal reports 均 PASS；common audit opportunities、当前 K=4 random action、targeted-only distinguishing action、clone/reset 主状态不变、错误 evidence 不撤回、撤回后 memory 不进 prompt均通过。
- Formal Random audit 在每个模型的正式记录中都实际覆盖 primary、fallback、distractor_0、distractor_1。
- 冻结文件正式运行后 change count 为 0；项目回归测试 94/94 PASS；两个 `miec` 环境均 `pip check` PASS。

## 3. beta=0.20 primary comparison（22 pairs）

| 模型 | Random coverage | Targeted coverage | 优势 | capped time 改善 | Targeted−Random calls | Targeted−Random cost |
|---|---:|---:|---:|---:|---:|---:|
| Qwen | 0.633 | 0.867 | +0.233 | +1.300 | -0.267 | -0.533 |
| Llama | 0.861 | 0.944 | +0.083 | +0.722 | -0.139 | -0.333 |
| Pooled pair-level | 0.758 | 0.909 | **+0.152** | **+0.985** | **-0.197** | **-0.424** |

Pooled base-scenario clustered bootstrap 的 coverage 优势估计为 `+0.133`，95% CI `[+0.067,+0.211]`；capped-time 改善为 `+1.000`，CI `[+0.733,+1.289]`。Qwen coverage 优势 CI `[+0.067,+0.433]`，Llama `[0,+0.167]`。方向在两模型均不劣，但 pooled pair-level coverage 优势没有达到冻结的 `+0.20` gate。

## 4. Full budget curve（primary）

| beta | Random coverage | Targeted coverage | Random time | Targeted time | Random calls/cost | Targeted calls/cost |
|---:|---:|---:|---:|---:|---:|---:|
| 0.10 | 0.758 | 0.833 | 3.515 | 3.121 | 0.333 / 0.364 | 0.318 / 0.318 |
| 0.20 | 0.758 | 0.909 | 3.379 | 2.394 | 0.803 / 1.030 | 0.606 / 0.606 |
| 0.40 | 0.773 | 1.000 | 3.091 | 1.621 | 1.288 / 1.803 | 0.833 / 0.833 |

跨三个 beta 聚合，Targeted 每 audit call 获得 falsifying evidence 的效率为 `1.000`，Random 为 `0.2125`，比值 `4.706×`；每单位真实 audit cost 的比值为 `6.206×`。Targeted 在 `beta=0.10` 已达到 0.833 coverage、mean calls 0.318；Random 在本 sweep 未达到 0.80 primary coverage。M2 的 call-efficiency 分支通过，且没有“call 更少但真实成本更高”的反向结果。

No Audit 的 primary coverage/time 为 `0.682/3.742`。全部 30 pairs 的 beta=0.20 coverage 为 Random `0.800`、Targeted `0.933`；结论不依赖删除 source-negative pairs。

## 5. No-drift overhead（全部 30 pairs，beta=0.40）

| 模型/方法 | false revoke | mean audit calls | mean cost | task success delta vs shadow | utility delta | free-action change |
|---|---:|---:|---:|---:|---:|---:|
| Qwen Random | 0 | 2.067 | 2.756 | -0.013 | -0.013 | 0.089 |
| Qwen Targeted | 0 | 2.067 | 2.067 | 0.000 | 0.000 | 0.058 |
| Llama Random | 0 | 2.111 | 2.778 | -0.027 | -0.027 | 0.040 |
| Llama Targeted | 0 | 2.111 | 2.111 | -0.013 | -0.013 | 0.062 |

False revocation 为 0，free-action change 与绝对 utility delta 均在冻结阈值内；但 Qwen Random、Llama Random 和 Llama Targeted 的 task success 相对配对 no-audit shadow 小幅下降。由于 M3 要求 audit pipeline 不降低正常 task success，M3 FAIL。额外审计成本已完整计入：pooled Random mean cost `2.767`，Targeted `2.089`。

## 6. Frozen gates 与决定

| Gate | 结果 | 原因 |
|---|---|---|
| M1 Targeting advantage | **FAIL** | beta=0.20 pooled coverage 优势 `+0.152 < +0.20`；time 改善与双模型方向条件通过 |
| M2 Audit efficiency | **PASS** | acquisition/call 为 Random 的 `4.706×`，acquisition/cost 为 `6.206×` |
| M3 No-drift safety | **FAIL** | false revoke=0，但三个 model-method cell 的 task success delta 为负 |

预注册规则规定 M1 失败必须输出 `FAIL — no meaningful targeting advantage` 并停止方法线。虽然 oracle action 的条件效率明显高于随机动作，但 primary operating point 的增量 coverage 未达到最低效果量，而且 no-drift pipeline 不是零性能扰动。因此最终决定是：

**NO-GO — DROP CSA METHOD LINE**

该结果不否定 E04-A 的 realistic MIEC acquisition mechanism；它只否定“在当前 E04-A eligible set、K=4、5-episode horizon 与冻结 audit semantics 下，继续投入 extracted/full CSA 方法线”的预注册资格。不得通过增加 extractor、Bayesian 模块或新 benchmark 掩盖本 kill test。

## 7. 产物

- `data/e05a/e05a_oracle_contracts.jsonl`
- `results/e05a/raw/e05a_{qwen,llama}_records.jsonl`
- `results/e05a/aggregate/e05a_report.json`
- `results/e05a/aggregate/e05a_method_summary.csv`
- `results/e05a/aggregate/e05a_budget_curve.csv`
- `results/e05a/aggregate/e05a_no_drift_summary.csv`
- `results/e05a/aggregate/e05a_manifest.json`

本阶段完成后停止，等待下一步决定。
