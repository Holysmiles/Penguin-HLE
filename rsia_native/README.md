# RSIAgent 原生适配 · Evo-Bench HLE

**实验使用上游的 PenguinAgent 和 RSIAgent 0.2.0。** HLE 负责出题、训练反馈、答案格式和最终判分。没有自编的课程调度或经验更新算法。旧版记录见 Windows 归档内的 V1、V2 目录。

## 以哪些原始文件为准

| 上游资料 | 移植内容 |
|---|---|
| [作者的 PR #53 复现命令](https://github.com/Prism-Shadow/penguin-harness-benchmark/pull/53) | Harbor 0.23.0，PenguinHarness 0.2.20，`penguin_agent:PenguinAgent`，`max_turns=-1`，`run_timeout=task`，`-n 1 -k 1`。三段独立任务分别使用训练包、空状态、冻结包 |
| [固定提交的 PenguinAgent](https://github.com/Prism-Shadow/penguin-harness-benchmark/tree/0645eeca6a747a24ed25941b5d56cadb1454f100/agents/penguin_agent) | 直接从同级 `penguin-harness-benchmark/agents` 加载原代码。没有修改上游 `agent.py`、`run.sh`、`helper.mjs`，没有经由 V1 或 V2 的优化器 |
| [GDPEvo 连续训练任务](https://github.com/Prism-Shadow/gdpevo-essential/blob/5f1657bac40aea2fea37ecf0d8dffebba2048ef0/penguinharness-benchmark-gdpevo-essential-coverage-review-train/tasks/train_tasks/instruction.md) | 一次开放组内的全部题目，持续会话、文件和进程。模型自行决定练习和修订顺序，按需调用 `POST /api/judge`，最后交付答案和 Skill |
| [训练时间及产物约定](https://github.com/Prism-Shadow/gdpevo-essential/blob/5f1657bac40aea2fea37ecf0d8dffebba2048ef0/penguinharness-benchmark-gdpevo-essential-coverage-review-train/tasks/train_tasks/task.toml) | 训练可用 21,600 秒，Harbor 额外预留 210 秒用于终止和清理。训练成绩取最终提交的各题得分均值 |
| [RSIAgent 原插件](https://github.com/KeBbboy/rsiagent-rsi-toolkit/tree/v0.2.0/skills/rsiagent) | `SKILL.md` 和随附脚本保留原始字节。训练包仅在默认 Agent 指令里追加使用该插件连续训练的要求 |
| [0.2.20 的状态初始化](https://github.com/Prism-Shadow/penguin-harness/blob/70fb5f3182b377fa01746b7cea62990c2b64df89/packages/core/src/state/agent-state.ts#L148-L257) | 缺少 `system_config.yaml` 会触发初始化，导致预先写入的 `AGENTS.md` 被重置。使用隔离生成的干净默认状态制作训练和冻结包，不复制用户日常使用的 Agent 记忆 |

## 具体运行过程

1. **连续训练**。将 32 道 HLE 训练题打包成一个 `train_tasks`。所有题面在 `/app/train_tasks/<id>/instruction.md`。训练环境没有留出题和参考答案。中途可以不判分，也可以多次判分，重复提交不做宿主缓存。可选训练接口只返回 HLE 的分数和正误。
2. **最终提交和冻结**。训练结束时读取 `/app/submission/answers/<id>.txt` 与 `/app/submission/skill/`。32 份最终答案单独计分，保留 HLE 空答和判分规则。将导出的整个技能目录放入干净的默认状态 `skills/hle/`，保留辅助文件，在默认 `AGENTS.md` 追加使用技能且不修改的要求。训练答案、日志和训练插件均不随技能交付。没有冻结训练集二次复测和候选筛选。
3. **空状态对照**。上游原生适配器对 128 道测试题各执行一次，不传 `agent_state_tar`。这组结果需重新测量，已有 V1 的 53/128 只作历史记录。
4. **冻结状态对照**。给同一适配器传 `FROZEN.tar.gz`，逐题创建新容器，同样的 128 题各执行一次。按题号配对，统计正确数及百分点变化。两组均无训练反馈接口，最终判分发生在提交之后。

## 哪些差异仍然存在

- GDPEvo 按业务场景训练，每个场景单独生成技能。Evo-Bench HLE 已有一个 32/128 划分，这里按一个任务组执行，不另外划分学科。题目要求提交文本，采用 HLE 原有的规则判分和 DeepSeek Flash 等价判分。
- 原公开成绩使用 DeepSeek 做题。本实验沿用既定 Gemini Hydrogen medium 或 GPT-6.2-Sol max。模型只在所选的一组实验内比较，训练和测试使用同一模型。
- 默认使用 HLE 的 40 分钟单题预算。GDPEvo 单题为 4 小时，可在独立输出目录指定 `--test-seconds 14400`。两组预算的成绩应分开标记。
- 使用上游支持的本地安装包。HLE 在 Docker 中关闭外网，用本地转发提供模型推理和训练判分。与作者的直接 API 域名放行方式不同，真实密钥留在宿主。宿主不会给模型额外的解题指导。
- 作者没有在 PR 中附上其实际训练包与冻结包的全部字节。这里按作者公开说明构造对应包。两句使用技能的指令为本地实现。无法据公开资料承诺逐字节重现作者的私有运行状态。

## 运行与复查

在 WSL 中执行。每次正式运行使用新目录，已有目录会保留。预检只在临时目录生成题包并检查依赖。

```bash
cd ~/penguinharness-env/Penguin-HLE-RSIAgent-native
bash rsia_native/launch.sh gemini-hydrogen
bash rsia_native/launch.sh gpt-6.2-sol
bash rsia_native/launch.sh --smoke
../Penguin-HLE/.venv/bin/python -B -m unittest rsia_native.test_native -v
```

下列正式命令消耗额度，一次执行连续训练、空状态测试、冻结测试。脚本不会启动其他优化方法。运行期间可从 `jobs/rsia-native/<model>/jobs/` 查看三个阶段的 Harbor 日志。

```bash
cd ~/penguinharness-env/Penguin-HLE-RSIAgent-native
bash rsia_native/launch.sh gemini-hydrogen --run
../Penguin-HLE/.venv/bin/python -B -m rsia_native.audit jobs/rsia-native/gemini-hydrogen
```

结果目录包含 `condition.json`、`TRAIN.tar.gz`、`FROZEN.tar.gz`、`selection.json`、`train.json`、`baseline.json`、`frozen.json` 和 `compare.json`。`receipts/` 为私有判分材料。审计程序只读复查实际主会话提示、配置、逐题回执和配对结果，不要求模型必须调用子 Agent、必须运行某个 Python 函数或必须提交特定格式的学习日志。

运行依赖同级 `Penguin-HLE` 的虚拟环境、数据和私有配置、同级上游 benchmark 工作树、`rsi-toolkits` 安装包、`~/.config/hle/env.sh` 和本地 Docker 镜像。现有机器已经配置。主工作树、V1 和 V2 原始结果保留。
