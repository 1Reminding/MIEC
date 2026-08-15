# MIEC 项目入口

本目录是 MIEC（Memory-Induced Evidence Censoring）研究的核心代码与文档根目录。研究目标是判断：一条形成时正确且有用的 procedural memory，是否会通过改变 Agent policy、抑制区分性行动，从而阻止能够证伪该 memory 的新证据进入 trajectory。

## 当前状态

- 当前阶段：E00 与 post-E00 novelty review 均已完成
- 状态：E00-A `PASS`、E00-B `PASS`、E00-C `FAIL`
- E00 决策：`NO-GO / REDIRECT`
- 当前研究处置：`ARCHIVE / HOLD`
- 首要任务：维护可重放资产；只有显式采纳 H-EVAL 并先完成 E01 预注册，才恢复新实验
- 最近更新：2026-08-10

## 阅读顺序

1. 当前决策：[docs/MIEC_Pivot_Novelty_Review_2026-08-10.md](docs/MIEC_Pivot_Novelty_Review_2026-08-10.md)
2. E00 实验：[docs/MIEC_E00_OffSupport_KillTest_2026-08-10.md](docs/MIEC_E00_OffSupport_KillTest_2026-08-10.md)
3. 总体设计：[MIEC_MASTER_v1.7_0815.md](MIEC_MASTER_v1.1_0810.md)

先读 pivot decision 判断当前是否允许启动实验；需要 E00 证据时读阶段文档，需要历史定义与设计时再查 Master。

## E00 已回答的问题

1. 自然生成的 source memory 有正效用；
2. memory 稳定压低 distinguishing action；
3. Forced Exposure 提高 evidence coverage，但没有改善行为效用或路径；
4. GLOVE-style verifier 存在 on-support / off-support trigger gap。

因此 acquisition-only 解释未通过 E00：直接反证到达后，模型仍未恢复短路径。当前不进入 ToolMaze-Stream 或完整 CSA。经审计的组合决策见 `results/e00/aggregate/e00_final_decision.json`。

## 目录约定

后续核心代码直接放在本目录下：

```text
agentmemory/
├── README.md
├── MIEC_MASTER_v1.1_0810.md
├── docs/
├── configs/
├── data/
├── envs/
├── agents/
├── memory/
├── baselines/
├── evaluation/
├── scripts/
├── tests/
└── results/
```

不要在 `/mnt/liyang/xingqinghua` 下另建含义重复的 `project/`。只有实际需要时才创建目录，避免空目录和提前铺设未使用模块。

## 实验与文档规则

- 所有 run 必须由 config、seed、model ID 和代码版本重放；
- raw JSONL 与 aggregate/figure 分开，aggregate 必须能由 raw logs 重建；
- 环境 ground truth 可写日志，但不能泄漏进 Endogenous observation；
- 异常和失败 run 必须保留并说明，不只保存成功汇总；
- 先在阶段文档填写 Results 和 Decision，再决定是否回写 Master；
- 只有复核后的实验结果、冻结设计、路线变化或 novelty 变化进入 Master；
- 不把逐步调试流水账、临时猜测或重复背景写入说明文档。

## 下一执行顺序

1. 不启动 ToolMaze-Stream、adjudication-only 方法或 full CSA；
2. 保留并维护 E00 的 raw、aggregate、figure、manifest 和自动 finalizer；
3. 当前没有排队中的模型 run；
4. 若决定重启，只采用 pivot 文档中的 H-EVAL，并先写清多域、多模型、matched interventions 和拒绝条件；
5. E01 文档通过审阅后才创建对应代码与正式运行配置。
