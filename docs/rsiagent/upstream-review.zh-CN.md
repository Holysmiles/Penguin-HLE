# 实验 3｜RSIAgent 上游实现与 HLE 适配对照

核对时间为 2026 年 12 月 12 日。结论适用于下列仓库版本、已合入的评测记录和明确标出的待合并提案。

**评审结论**　Penguin-HLE 原始入口没有 RSIAgent。PenguinHarness 社区已发布同名插件，并在 GDPEVO Essential 上有正式的冻结 Skill 对照实验。本次复用了同一插件，自行实现了 Evo-Bench HLE 的批量课程调度、经验投递和评测。建议标注为 **RSIAgent（Penguin-HLE 固定题库适配版，hle-batched-v1）**。

## 一、哪些部分原来就有

| 来源 | 可核实的事实 |
| --- | --- |
| [HelloSCM/Penguin-HLE 的命令行](https://github.com/HelloSCM/Penguin-HLE/blob/1e54c221ac16368ee8d39a8bbf415dcc1c07ee63/hle_diamond/__main__.py#L25)及[算法注册表](https://github.com/HelloSCM/Penguin-HLE/blob/1e54c221ac16368ee8d39a8bbf415dcc1c07ee63/hle_diamond/optimizer/__init__.py#L15) | 本地适配前备份、提交 `1e54c22` 和查询时公开主分支都只接受 `skillopt`、`skilladam`、`rrsi`。RRSI 和 RSIAgent 是两个不同方法。 |
| [PenguinHarness 主仓库插件说明](https://github.com/Prism-Shadow/penguin-harness/blob/main/plugins/README.md)及[社区集成任务 #34](https://github.com/Prism-Shadow/penguin-harness-community/issues/34) | 主仓提供通用插件和自进化能力。RSIAgent 的社区集成任务落在插件索引仓库，由 KeBbboy 实现。 |
| [插件索引](https://github.com/Prism-Shadow/penguin-harness-plugins/blob/main/index/%40kebbboy/rs/ia/rsiagent/0.2.0/manifest.toml)及[插件 PR #20](https://github.com/Prism-Shadow/penguin-harness-plugins/pull/20) | 插件为 `@kebbboy/rsiagent@0.2.0`。本地训练使用的 tgz 的 SHA-512 与索引完整一致。Quick Start 是合成演示，真实评测还需要接入任务环境和判分器。 |
| [基准仓库 PR #53](https://github.com/Prism-Shadow/penguin-harness-benchmark/pull/53)和[榜单记录](https://github.com/Prism-Shadow/penguin-harness-benchmark/blob/main/leaderboards/rsiagent-gdpevo-essential/leaderboard.yaml) | 2026-12-02 合入，覆盖 6 个 GDPEVO Essential 场景。该 PR 的 49 个变更文件都是 YAML 实验和榜单记录，没有随 PR 发布可直接调用的 HLE 训练器或完整冻结包。 |
| [基准仓库数据清单](https://github.com/Prism-Shadow/penguin-harness-benchmark#readme)及[HLE 跨 Harness 提案 #50](https://github.com/Prism-Shadow/penguin-harness-benchmark/pull/50) | 仓库列出了 HLE-Diamond Reasoning-50（25/25）。查询时仍开放的 #50 是另一个 500/500 方案，[方法列表](https://github.com/HelloSCM/penguin-harness-benchmark/blob/73e2120962a7281b09424038c3b7c6b9ea859f92/hle_diamond/__main__.py#L25)仍只有上述三种。未发现可直接用于本次 Evo-Bench HLE 32/128 的 RSIAgent 成套实现。 |

## 二、上游评测怎样接入，和本次哪里不同

上游依据为 [#53 的复现说明](https://github.com/Prism-Shadow/penguin-harness-benchmark/pull/53)、[固定版本 Harbor 适配器](https://github.com/Prism-Shadow/penguin-harness-benchmark/blob/0645eeca6a747a24ed25941b5d56cadb1454f100/agents/README.md#L104-L106)和[插件的连续训练说明](https://github.com/KeBbboy/rsiagent-rsi-toolkit/blob/v0.2.0/skills/rsiagent/SKILL.md#L69-L82)。本次依据为适配补丁和正式实验核验记录。

| 维度 | 已合入的 GDPEVO 评测 #53 | 本次 Gemini × Evo-Bench HLE |
| --- | --- | --- |
| 任务与运行环境 | 6 个场景分别训练。每场景的 5 项训练任务在一个 Harbor 容器、一次持续会话内可用 | 32 条无 Skill 基线记录共享给优化器。控制器持续运行，每次实际答题使用干净会话 |
| 训练输入与控制 | 通过 `agent_state_tar` 加载含插件 Skill 和连续训练指令的训练包，方法在场景内组织学习 | 宿主限制题号、配对与预算。14 次目标尝试、9 次相关练习、9 次原题重试，另用 32 题做锁定复测 |
| 经验更新 | 插件规范要求保留依据、条件、结果和不确定性。公开评测没有逐条公布记忆内容，不能推断具体更新策略 | 每批将规则、来源、题号和判定追加到宿主记忆。执行端只接收去重后的适用条件和动作，共 21 条，没有独立的修订、删除或检索接口 |
| 冻结产物 | 复现说明将 Skill 及配套源码放入场景目录，通过 `AGENTS.md` 要求测试时读取且不修改。[插件作者的示例](https://github.com/Prism-Shadow/penguin-harness-plugins/pull/20)明确用到了辅助程序 | 导出唯一的 `skills/hle-solver/SKILL.md`。冻结前后和每题实际读取的文件均有摘要校验 |
| 测试 | 每场景 5 题，分别用原始 Agent 和冻结包在新容器中各测 1 次。DeepSeek V4.1 Flash 1017，max，按场景取平均分 | Gemini Hydrogen，medium，128 题各测 1 次。HLE 规则与 DeepSeek 等价判分，度量答对题数 |
| 结果 | 六场景平均分 56.44 → 60.43，增加 3.99 分 | 53/128 → 54/128，增加 0.78 个百分点。7 题转对、6 题转错 |

另有[待合并的跨模型提案 #64](https://github.com/Prism-Shadow/penguin-harness-benchmark/pull/64)，包括 [Gemini Hydrogen 的冻结 Skill 记录](https://github.com/kuromi9527/penguin-harness-benchmark/blob/d5956228a580173c16b2cdbd9a77001d5062328e/experiments/gdpevo-essential-cross-rsi/gdpevo-essential-coverage-review-rsiagent-penguin-gemini-4-hydrogen-20261207/meta_info.yaml)。其任务仍是 GDPEVO，采用 xhigh、测试重复 3 次。不同模型、题库、预算和计分方式下的分差不宜直接比较。

## 三、对方法保真度的判断

[RSIAgent 论文第 3 节](https://arxiv.org/html/2609.15364v2)描述的是持续学习、修订并冻结经验。[插件协议代码](https://github.com/KeBbboy/rsiagent-rsi-toolkit/blob/v0.2.0/skills/rsiagent/scripts/rsi.py#L158-L211)提供单目标深度循环，插件另有适用于连续训练的说明。公开的 #53 没有给出逐步执行证据，无法断言每个场景都调用了 `Protocol.deep()`，或使用了向量检索和自动淘汰旧经验。

本次 HLE 复用 `Protocol.broad_wave` 和 `FrozenMemory`，由宿主接管深度调度。导出 Skill 有上游先例。更应评审的是，执行端收到的短规则能否保留足够的知识，以及固定练习是否能覆盖实际薄弱点。本次 9 次原题重试均未改对，但这项观察无法识别原因。

若要检验经验压缩的影响，可固定同一份已冻结训练记忆、模型和执行预算，对比只含短规则的 Skill 与附带经过脱敏的适用边界、失败模式和验证方法的 Skill 包。两组均不得带入原题答案或判分材料。首先在训练侧或另设开发集上确定方案，保留本轮留出成绩。课程调度的影响另做对照，避免同时改变多项因素。
