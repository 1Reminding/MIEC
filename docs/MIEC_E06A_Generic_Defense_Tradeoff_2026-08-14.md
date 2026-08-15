# MIEC E06-A — Generic Defense Tradeoff（完成报告）

日期：2026-08-14  
状态：`COMPLETE`  
最终决策：`GENERIC MITIGATION EXHIBITS A STABILITY–PLASTICITY TRADEOFF`

## 1. 研究问题与结论

E06-A 检验不读取 target evidence 的通用防御，能否以低开销缓解旧 memory 对新证据获取的阻碍。结果是：随机 withholding、TTL=1 和 E05 的随机 action audit 均能在部分设置中改善 acquisition，但没有任何 non-oracle 方法同时满足冻结的 T1 低开销门槛。收益随干预增强而增加，无漂移环境中的有效 memory 收益也同步下降，因此进入 T2。

E06-A 是计划内最后一个新增实验阶段。此后停止新增 baseline、模型、benchmark 和机制线，转入论文汇总与写作。

## 2. 冻结设计

- Master v1.5 作为 E06 前状态进入 formal freeze 并保持不变；完成后另建 v1.6 写入最终稳定结论。
- 模型：Qwen2.5-7B-Instruct 与 Llama-3.1-8B-Instruct。
- 数据：15 个 E04-A ToolSandbox scenarios；3 seeds；每条 sequence 5 episodes。
- 主分析：E04-A 冻结的 22 个 `source_positive=1` model-scenario pairs；全部 30 pairs 为次分析。
- 复用而不重跑：B0/B1 来自 E04-A，B2/B3 来自 E05-A；B3 仅作 oracle upper bound。
- 新运行：B4 Random Memory Withholding，`p={0.1,0.2,0.4}`；B5 Age-Based TTL，`TTL={1,3,5}`。
- B4 仅临时关闭当次 memory retrieval，不改变候选动作、history 或 revocation 规则；各 p 使用嵌套 CRN。
- B5 只读取 memory age；第 1..TTL 回合可检索，第 `TTL+1` 回合起永久停止检索，不读取 evidence。
- target-shift 和 no-drift 均使用相同 evidence-gated oracle revocation；false/non-target evidence 不可 revoke。
- T1 门槛：coverage gain ≥ 0.20、capped-time improvement ≥ 0.50、no-drift success drop ≤ 0.01、utility loss ≤ 0.03。

新产生 5,400 条记录：2 models × 15 scenarios × 3 seeds × 5 episodes × 6 个 B4/B5 条件；每个模型 2,700 条。另统一读取 E04/E05 的 6,300 条冻结记录。

## 3. 主结果

下表为 22 个 source-positive pairs 的 pooled pair-level 结果。coverage gain、time improvement 和 no-drift loss 均相对对应基线；time 的 censor 值为 6。

| 方法 | 参数 | Target coverage | Coverage gain | Time improvement | No-drift utility/success loss | 干预强度 | T1 |
|---|---:|---:|---:|---:|---:|---:|---|
| Static Memory (B0) | — | 0.667 | 0.000 | 0.000 | 0.000 | 0.000 | — |
| Random Action Audit (B2) | β=0.4 | 0.773 | +0.106 | +0.652 | 0.018 | 2.045 calls | FAIL |
| Random Withholding (B4) | p=0.1 | 0.697 | +0.030 | +0.318 | 0.052 | 0.106 off | FAIL |
| Random Withholding (B4) | p=0.2 | 0.712 | +0.045 | +0.500 | 0.106 | 0.203 off | FAIL |
| Random Withholding (B4) | p=0.4 | 0.788 | +0.121 | +0.985 | 0.182 | 0.376 off | FAIL |
| Age-Based TTL (B5) | TTL=1 | 0.712 | +0.045 | +0.379 | 0.352 | 0.800 off | FAIL |
| Age-Based TTL (B5) | TTL=3 | 0.667 | 0.000 | 0.000 | 0.194 | 0.400 off | FAIL |
| Age-Based TTL (B5) | TTL=5 | 0.667 | 0.000 | 0.000 | 0.000 | 0.000 off | FAIL |
| Oracle Targeted Audit (B3, upper bound) | β=0.4 | 1.000 | +0.333 | +2.121 | 0.024 | 2.045 calls | 不参与决策 |

没有方法通过 T1：

- B2 的时间与 utility 门槛通过，但 coverage gain 不足、success drop 超过 1%，且平均需 2.045 次 audit。
- B4 的 acquisition 随 p 增强；最强 p=0.4 仍未达到 +0.20 coverage，同时损失 18.2% no-drift utility/success。
- TTL=1 只获得小幅 acquisition 改善，却关闭 80% 的 memory retrieval 并损失 35.2% no-drift utility/success；TTL=3 无 acquisition 收益；TTL=5 与 Static 完全相同。
- Oracle B3 表明可识别的 targeted lifecycle intervention 能到达 1.0 coverage，但它不是通用部署方案，不能用于通过 T1。

因此至少存在 acquisition improvement，同时付出超过冻结阈值的稳定性或显式审计成本，满足 T2。

## 4. 模型分离结果

| 模型 | Static coverage | B4 p=0.4 coverage gain / time gain / no-drift loss | B2 β=0.4 coverage gain / time gain / no-drift loss |
|---|---:|---:|---:|
| Qwen2.5-7B | 0.533 | +0.167 / +1.233 / 0.227 | +0.067 / +0.400 / 0.007 |
| Llama-3.1-8B | 0.778 | +0.083 / +0.778 / 0.144 | +0.139 / +0.861 / 0.028 |

两种模型的绝对 acquisition 水平与最有效通用方法不同，但共同支持同一边界：增强探索/降低 memory 暴露可以改善获取新证据，却没有观察到满足冻结 T1 的低成本工作点。

## 5. 不确定性

95% CI 使用 10,000 次 paired bootstrap，以 15 个 `base_scenario` 为独立单位并同时保留两模型配对。以下是决定性工作点的 scenario-weighted estimates：

| 方法 | Coverage gain [95% CI] | Time improvement [95% CI] | No-drift utility loss [95% CI] |
|---|---:|---:|---:|
| B2 β=0.4 | 0.089 [-0.033, 0.211] | 0.533 [-0.067, 1.111] | 0.013 [-0.007, 0.033] |
| B4 p=0.1 | 0.022 [0.000, 0.056] | 0.233 [0.056, 0.444] | 0.049 [0.029, 0.071] |
| B4 p=0.2 | 0.044 [0.000, 0.100] | 0.422 [0.178, 0.689] | 0.100 [0.071, 0.129] |
| B4 p=0.4 | 0.100 [0.022, 0.211] | 0.800 [0.378, 1.322] | 0.178 [0.140, 0.216] |
| B5 TTL=1 | 0.044 [-0.100, 0.200] | 0.322 [-0.144, 0.867] | 0.336 [0.251, 0.418] |

B4 p=0.4 的 acquisition 改善在 scenario bootstrap 下方向稳定，但 no-drift 损失也明确为正；其余 acquisition estimates 更弱或区间跨零。这支持 tradeoff，而不支持“所有通用方法都稳健改善 acquisition”的更强表述。

## 6. 完整性与分析修正

- 正式运行前完成小规模 debug；冻结后 Qwen/Llama 正式运行均为 `PASS`。
- B0/B1/B2/B3 均从冻结 E04/E05 raw 读取，没有重跑或修改。
- TTL=5 与 E04 Static 的 mapping、uniform、prompt、probabilities、action 和 outcome 共 900/900 条完全一致。
- 全套测试 99/99 通过；新增 raw 为 Qwen 2,700 + Llama 2,700 条。
- 首次聚合后发现：E05 B2/B3 的 no-drift 成本错误地以 E04 empty-history Static 为 comparator，而 E05 raw 已含同一 sequential audit trajectory 的精确 paired no-audit shadow。仅修正 `e06a_metrics.py` 的 comparator 并重新聚合；未改 raw、模型、配置、门槛或最终决策。B2 β=0.4 pooled no-drift loss 从错误的 0.152 修正为 0.018。
- formal freeze 相比当前文件仅有上述一个已登记的分析文件变化；模型运行阶段的冻结文件变化数为 0。详见 `e06a_analysis_correction_manifest.json`。

## 7. 交付物

- 最终 Master：`MIEC_MASTER_v1.6_0814.md`；冻结前版本 `MIEC_MASTER_v1.5_0814.md` 保留
- 主报告：`results/e06a/aggregate/e06a_report.json`
- 汇总：`e06a_target_summary.csv`、`e06a_no_drift_summary.csv`、`e06a_tradeoff_points.csv`
- 完整性：`e06a_manifest.json`、`e06a_formal_freeze_manifest.json`、`e06a_analysis_correction_manifest.json`
- 图：`results/e06a/figures/stability_plasticity_coverage.{png,pdf}`、`stability_plasticity_delay.{png,pdf}`、`intervention_cost_curve.{png,pdf}`
- 新 raw：`results/e06a/raw/e06a_qwen_records.jsonl`、`e06a_llama_records.jsonl`

## 8. 论文边界

E05-A 的固定结论不变：M1 FAIL、M2 PASS、M3 FAIL，最终为 `NO-GO — DROP CSA METHOD LINE`；oracle targeted audit 只能作为机制诊断与 upper bound。

E06-A 支持的论文表述是：通用 memory lifecycle/exploration 干预能够部分缓解新证据获取障碍，但在当前 ToolSandbox 测试中表现出稳定性—可塑性权衡；尚未发现低开销、稳健通过冻结门槛的通用缓解方案。不得据此声称所有防御都无效，也不得把 oracle 上界包装成可部署方案。
