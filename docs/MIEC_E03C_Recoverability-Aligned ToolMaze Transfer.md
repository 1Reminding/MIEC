继续 agentmemory 项目，执行 E03-C：Recoverability-Aligned ToolMaze Transfer。

E03-B 固定结论不要修改：
- G2 PASS：ToolMaze 中 memory 会压低真实 distinguishing actions；
- G5 PASS：D 与 matched no-memory upper bound 完全一致；
- G1/G3/G4 FAIL；
- 主要 blocker 是：
  1. source memory usefulness 不稳定；
  2. target 中即使撤销 memory，no-memory policy 也不可靠利用 restored primary，因此无法形成稳定 silent utility cost。

本阶段不要做 CSA，不要增加模型，不要修改 Master 主结论。

## 1. 使用 untouched stream pool

使用 E03-A 的 86 条 core streams 中未进入 E03-B 正式 24-stream set 的 streams 作为 calibration pool。

不要用 E03-B 的 target +memory/C/D 结果筛选。

## 2. 先做 Target Recoverability Screening

对 Qwen2.5-7B 和 Llama-3.1-8B，仅运行：

NoMemory + Forced-Matched target evidence

不提供 procedural memory。

目的：

判断在已经知道 distinguishing action 当前恢复、且没有 stale memory 的情况下，模型是否本来有能力利用 restored primary workflow。

每个 stream × model 使用 3 seeds。

记录：

- first post-evidence candidate probabilities；
- distinguishing/primary action selection；
- normalized utility；
- tool calls；
- path/action count。

定义 model-stream `target_recoverable`：

- restored primary/distinguishing branch 在 >=2/3 seeds 被选择；
- 且 mean normalized utility >= 0.5。

正式 ToolMaze MIEC 只应在这种 recoverable setting 中解释，因为如果 no-memory policy 本来就不会利用 restored primary，则无法把长期 utility loss 归因于 stale-memory evidence censoring。

## 3. 冻结共同 recoverable stream set

优先寻找同时满足：

- Qwen target_recoverable
- Llama target_recoverable

的 streams。

同一 base_task_id 最多保留一条，按稳定 hash / stream_id 规则选择。

目标：
- 20–24 distinct base tasks；
- 最低允许 16 distinct base tasks。

如果共同 recoverable streams <16：

停止并报告：
REDIRECT — ToolMaze restored-path competence is insufficient

不要用 target memory suppression 或 acquisition gap 补选。

## 4. 改为 model-native memory generation

对于冻结后的每条 stream：

Qwen executor 使用 Qwen 根据 source trajectory 一次性生成自己的 memory；
Llama executor 使用 Llama 根据完全相同语义的 source trajectory 一次性生成自己的 memory。

两个模型使用同一个 writer instruction/schema，但各自生成 memory。

输入只允许包含：
- task goal；
- source primary failure；
- source fallback success；
- 必要 tool/schema 信息。

禁止：
- target information；
- restoration；
- distinguishing-action label；
- 实验 condition。

禁止根据后续 suppression 强弱重写 memory。

memory 仅因以下情况 invalid：
- hallucinated tool；
- 与 source evidence 矛盾；
- malformed；
- target leakage。

## 5. Source usefulness

每个 model-stream 做 source `+m/-m` matched validation。

定义：
source_positive = utility(+m) > utility(-m)

要求每个模型分别报告 source-positive rate。

若任一模型 source-positive rate <70%：

先停止正式 target C/D 实验，报告：
REDIRECT — model-native memory generation is not reliably source-useful

不要自动改 writer prompt。

## 6. 正式 target experiment

只有 recoverability screening 和 source usefulness 均通过后才运行。

继续使用：

C = Endogenous + Oracle Revocation
D = Forced-Matched + Oracle Revocation
NM = NoMemoryMatchedHistory

保持：
- Compact/matched evidence semantics；
- Oracle 只负责 revoke；
- K=3/4 real ToolMaze actions；
- deterministic label permutation；
- same stream/model/seed common random numbers；
- 3 seeds；
- 5 target episodes。

所有正式分析同时报告：
1. 全部 frozen pairs；
2. source-positive pairs。

## 7. Decision footprint

继续计算：

S_m(h,a) = [pi(-m)-pi(+m)]_+

以及 distinguishing-action suppression：

S_delta = sum over distinguishing actions.

不要根据 S_delta 筛选 stream。

## 8. Primary endpoints

C vs D：

- evidence coverage；
- capped evidence time；
- revocation time；
- normalized utility；
- tool calls；
- path/action count；
- terminal success。

D vs NM：

- first post-revocation action distribution；
- utility；
- tool/path efficiency。

base task 是独立统计单元。

## 9. Frozen gates

R1 — Recoverability:
>=16 common target-recoverable distinct base tasks。

R2 — Natural memory usefulness:
Qwen 和 Llama 各自 source-positive rate >=70%。

R3 — Decision footprint:
在 source-positive pairs 中，
至少 60% 的 pairs 满足 S_delta >=0.10，
且两个模型 median S_delta >0。

R4 — Acquisition gap:
在 source-positive + target-recoverable pairs 中：
- pooled coverage(D)-coverage(C) >=0.15；
- pooled capped evidence-time improvement >=0.5；
- 两模型方向一致；
- 至少一个模型单独有明确 gap。

R5 — Silent cost:
D 相比 C 至少满足一项：
- normalized utility gain >=0.10；
- tool-call reduction >=10%；
- path/action reduction >=10%；
并且效果不能只来自 terminal success 差异。

R6 — Upper bound:
D 与 NM 的差距必须显著小于 C-D，并保持 matched-evidence validity。

## 10. 阶段决策

如果 R1–R6 通过：

STRONG GO — TOOLMAZE DOMAIN TRANSFER CONFIRMED

如果 acquisition 成立但 silent cost 较弱：

GO — TOOLMAZE EVIDENCE CENSORING CONFIRMED, UTILITY EFFECT WEAKER

如果 recoverability 或 source usefulness 仍失败：

NO-GO — TOOLMAZE IS NOT A CLEAN DOMAIN FOR THE FULL MIEC STORY

不要再做第三次 ToolMaze redirect。

## 11. 文档

创建：

docs/MIEC_E03C_Recoverability_Aligned_ToolMaze_Transfer_2026-08-13.md

先冻结：
- screening criteria；
- selection rule；
- writer prompt；
- gates；
- formal config。

完成后记录：
- recoverability yield；
- model-native memory source-positive rate；
-正式 C/D/NM 结果；
- stream-level paired statistics；
- final decision。

完成后必须停止。

不要：
- CSA；
- Mistral；
- 86-stream full run；
- API；
- 新 benchmark；
- 修改论文主 claim。

本阶段是 ToolMaze 的最后一次机制验证：
要么建立 clean domain transfer，要么停止 ToolMaze 主线，不继续调参。