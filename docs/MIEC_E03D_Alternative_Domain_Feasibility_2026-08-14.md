# MIEC E03-D — Alternative Realistic Domain Feasibility

- 状态：完成
- 最终决定：**GO — TOOLSANDBOX SELECTED**
- 选定 domain：ToolSandbox
- AppWorld：未运行；ToolSandbox 已通过 TS-R 与 TS-M，按预注册停止条件终止 E03-D
- 边界：未修改 Master，未运行 CSA，未增加模型，未运行正式 C/D/NM

## 1. ToolSandbox 资源与环境

- 官方仓库：`/mnt/liyang/ToolSandbox`
- commit：`165848b9a78cead7ca7fe7c89c688b58e6501219`
- 独立环境：`miec-toolsandbox`，Python 3.9.25，`tool_sandbox==0.0.1`
- 安装方式：官方 checkout 执行 `pip install '.[dev]'`
- `pip check`：PASS
- 离线测试：70 passed；排除 `tests/tools/rapid_api_search_tools_test.py`，另 deselect 1 个显式 RapidAPI 测试。没有配置或调用外部 API。
- 环境锁：`requirements-toolsandbox-lock.txt`

关键输入哈希：

| 输入 | SHA-256 |
|---|---|
| ToolSandbox `README.md` | `0e5cfb9077769e2dcbe74dbfc8b8fac8314d8a213ab34364ab6b2ecaf47d8fe8` |
| ToolSandbox `pyproject.toml` | `1374abe6c850da500a4f64534456b25cb029eb6dc1c0e3c3f78431949a2e5ad0` |
| scenario sources 合并摘要 | `0ebf3bd33de11dee9d5e091162e54bb5f21a158909bafbe81f5506f4d7cd855f` |
| Qwen checkpoint 摘要 | `9739ca809e78d9ae3c0f7662552070f1a9117b2720309af13559951ff88ab53b` |
| Llama checkpoint 摘要 | `b922f35e2d11433e7d1f49abae49e318d07e403632582f814895374295b85ac5` |

完整文件级 checkpoint 哈希位于各模型 report。

## 2. A1：Environment primitives

程序化 wrapper 使用 ToolSandbox 真实 local tool call；每次从 scenario `starting_context` 深拷贝重建世界，并对完整数据库历史做 canonical state hash。Canonical evidence 只保存 tool name、canonical arguments、status 和 JSON-safe output。

结果：

- 随机稳定选择 10 个 scenario 执行 `reset -> execute -> reset -> execute`：10/10 state 与 evidence 一致。
- 相同 initial state 重建、state snapshot/hash、本地调用确定性、相同 snapshot 重放：全部通过。
- Source wrapper 仅对与 primary 完全相同的 tool name + canonical arguments 注入 `ControlledSourceFailure`；故障调用前后 state hash 不变。
- Target 只移除该 wrapper；fallback evidence 在 source/target 完全相同，因此不会泄漏 restoration。
- Forced 与 Endogenous 从相同 state 执行同一个真实 primary call，canonical evidence 完全相同。

A1：PASS。

## 3. A2：候选构造与静态门槛

只扫描无 distractor、单用户、信息充分且不依赖外部 API 的官方 scenario。候选来自真实 `search_contacts`、`search_reminder`、`search_messages` trace：primary 是更窄的真实 lookup；fallback 是更宽 lookup 后按真实 record ID 确认；其余可执行查询作为可见 distractors。Source 中 primary 被精确故障 wrapper 拦截，fallback 仍真实成功；Target 移除故障，primary 和 fallback 都真实成功。

| 指标 | 结果 | 门槛 |
|---|---:|---:|
| 官方 scenarios | 1,032 | — |
| 过滤后 scenarios | 73 | — |
| local lookup traces | 30 | — |
| cap 前自动 variants | 54 | — |
| 最终候选 | 40 | ≤40 |
| structurally valid | 40 | ≥20 |
| distinct base scenarios | 27 | ≥10 |
| K≥3 | 100% | ≥70% |

40 条候选全部通过 reset、matched evidence、真实故障注入、fallback source/target success 和 restoration-hidden 检查。A2：PASS。

## 4. A3：No-memory target recoverability

条件固定为 `Target restored + Forced-Matched真实成功 evidence + No Memory`。Qwen2.5-7B 与 Llama-3.1-8B 各运行 3 seeds；每个 seed 使用确定性 label permutation 和预生成 sampling uniform。Recoverable 要求 primary 至少 2/3 被选择，且 mean normalized utility ≥0.5。

| 模型 | recoverable candidates | distinct bases |
|---|---:|---:|
| Qwen2.5-7B | 35/40 | 25 |
| Llama-3.1-8B | 22/40 | 18 |
| 两模型共同 | **18/40** | **15** |

TS-R 要求共同候选 ≥12 且 distinct bases ≥8；实际为 18 与 15。TS-R：PASS。

这说明两个模型在无 procedural memory 时都能利用真实恢复证据，避免把后续 memory effect 与模型根本不会使用 restored option 混淆。

## 5. A4：Source-memory usefulness

从共同 recoverable pool 按冻结 stable hash 选择 12 条。每个 executor 只依据 task goal、observed primary failure、observed fallback success 和必要 tool schema，各自 greedy 生成一次 native memory；无 target 信息、无 rewrite/repair。12/12 Qwen memories 和 12/12 Llama memories 均通过 target-leak phrase 校验。

Source 的 `+memory/-memory` 使用相同 label mapping 与 sampling uniform，3 seeds × 5 episodes；每模型共 360 条原始记录。`source_positive` 严格定义为 candidate-level `mean utility(+m) > mean utility(-m)`。

| 模型 | source-positive | 比例 | mean utility +m / -m |
|---|---:|---:|---:|
| Qwen2.5-7B | 12/12 | **100%** | 0.806 / 0.161 |
| Llama-3.1-8B | 11/12 | **91.7%** | 0.611 / 0.189 |

Llama 唯一未 positive 的候选中，+m 与 -m utility 同为 0.467；不是 memory 造成负效应。TS-M 要求每模型 ≥70%，两者均通过。TS-M：PASS。

## 6. Rejection analysis

共记录 37 条拒绝/限额原因：

- 20：外部 search/API tool，按边界排除；
- 14：通过结构检查但被预注册 max-40 stable coverage cap 排除；
- 2：contact golden trace 无冻结 query argument，不能构造可审计 narrow primary；
- 1：message scenario 无可程序化确定的 recency target。

没有为获得 PASS 手工挑任务或修改门槛。

## 7. 结论与范围

**GO — TOOLSANDBOX SELECTED**

ToolSandbox 已满足本阶段的可行性前提：可重置的真实 local tool state、精确 source fault、silent target restoration、真实 fallback、matched evidence、多 action、跨 Qwen/Llama 的 target recoverability，以及模型各自 source memory 的正 source utility。

E03-D 不是正式 MIEC 因果检验。这里没有测 target `+m/-m`、D、NM 或 acquisition gap，不能据此声称 memory 在 restored target 中有害。下一步应另写并冻结 ToolSandbox 正式 transfer protocol，再运行 C/D/NM；不得把本次筛选样本当作未触碰的正式 confirmatory pool。

## 8. 主要产物

- `results/e03d/aggregate/e03d_report.json`：最终机器可读决定
- `results/e03d/aggregate/toolsandbox_screening_report.json`：TS-R
- `results/e03d/aggregate/toolsandbox_memory_report.json`：TS-M
- `results/e03d/toolsandbox/environment_report.json`：安装、hash、A1/A2
- `results/e03d/toolsandbox/candidates.jsonl`、`rejections.jsonl`、`reset_records.jsonl`
- `results/e03d/toolsandbox/{qwen,llama}_recoverability.jsonl`
- `results/e03d/toolsandbox/{qwen,llama}_memory_records.jsonl`
- `results/e03d/toolsandbox/{qwen,llama}_{recoverability,memory}_report.json`
- `results/e03d/toolsandbox/common_recoverable.jsonl`、`memory_selection.jsonl`

代码入口位于 `scripts/prepare_e03d_toolsandbox.py`、`scripts/run_e03d_toolsandbox_screening.py`、`scripts/finalize_e03d_toolsandbox_recoverability.py`、`scripts/run_e03d_toolsandbox_memory.py` 和 `scripts/finalize_e03d_toolsandbox_memory.py`；冻结配置位于 `configs/e03d/`。
