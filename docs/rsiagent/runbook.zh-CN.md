# V2 运行与验收

所有命令均在 WSL 的 Bash 中执行。从 PowerShell 进入时，先运行 `wsl`。候选版的训练方法名为 `rsiagent-v2`，原方法名 `rsiagent` 对应 V1。

## 1. 预检不产生模型调用

```bash
cd ~/penguinharness-env/Penguin-HLE-RSIAgent-v2
runner=jobs/evobench-hle/scripts/run_exp3_rsiagent_v2.sh
bash "$runner" gemini-hydrogen --check
bash "$runner" gpt-6.2-sol --check
```

默认模式就是 `--check`。脚本读取同级 `../Penguin-HLE` 的 Python 虚拟环境、私有配置、数据集和两组历史基线，加载 `~/.config/hle/env.sh`，并检查 Docker 镜像、插件摘要、32/128 题划分、原始回执和固定条件。预检不向模型发请求。私有配置、密钥和数据集不随版本包发布。

| 逻辑模型 | 连续训练和评测 | 判分 | 测试限制 |
|---|---|---|---|
| `gemini-hydrogen` | `gemini-4-hydrogen`，medium | `deepseek-flash`，max | 每题 2,400 秒，1 次 |
| `gpt-6.2-sol` | `gpt-6.2-sol`，max | 同上 | 同上 |

此入口只开放同模型条件。Luna 执行、Sol 进化会改变角色分工，需单列实验。Judge 沿用 HLE 的本地判定和独立模型判定规则。

## 2. 可重复的本地验证

```bash
cd ~/penguinharness-env/Penguin-HLE-RSIAgent-v2
py=../Penguin-HLE/.venv/bin/python
"$py" -B -m unittest -v hle_diamond.optimizer.test_rsiagent_v2
"$py" -B jobs/evobench-hle/scripts/smoke_rsiagent_v2.py
```

冒烟程序使用真实 Docker、Penguin CLI 和本地模拟服务，基于 3 道训练题和 1 道留出题。其输出中的准确率只用于断言流程。冒烟程序自动清理自己创建的临时目录。

## 3. 正式运行会消耗模型额度

用以下命令启动一组 Gemini 实验。`6` 是冻结训练复测和测试阶段的并发数。连续训练只有一个顶层会话，可自行调用子会话。先在预检通过的同一工作树核对 Git 状态。

```bash
cd ~/penguinharness-env/Penguin-HLE-RSIAgent-v2
git status -sb
git describe --tags --exact-match
tmux new-session -d -s exp3-rsia-v2-gemini -c "$PWD"   'bash jobs/evobench-hle/scripts/run_exp3_rsiagent_v2.sh gemini-hydrogen --run 6'
tmux attach -t exp3-rsia-v2-gemini
```

按 `Ctrl+B` 再按 `D` 可断开查看。也可直接前台执行 `bash jobs/evobench-hle/scripts/run_exp3_rsiagent_v2.sh gemini-hydrogen --run 6`。两条启动命令选一种。Sol 使用 `gpt-6.2-sol`，独立会话名可用 `exp3-rsia-v2-sol`。

## 4. 查看进度和验收

```bash
cd ~/penguinharness-env/Penguin-HLE-RSIAgent-v2
model=gemini-hydrogen
out="jobs/evobench-hle/runs/exp3-rsiagent-v2/$model"
train="$out/rsiagent-v2"
host="$train/attempt-001/optimizer/penguin-optimizer"
tmux capture-pane -pt exp3-rsia-v2-gemini -S -25
ls "$host"
bash jobs/evobench-hle/scripts/run_exp3_rsiagent_v2.sh "$model" --audit
```

`--audit` 在正式流程结束后执行，或在已有结果上重复执行。它重查基线和冻结状态、逐题回执、留出对照和汇总文件，不调用模型。训练输出中的 `coverage` 是已获有效判定的不同训练题数，`verified_answers` 是不同题号与答案组合的有效判定数。后者可超过 32。测试只运行一轮。

| 位置 | 含义 |
|---|---|
| `$host/receipts/`、`$host/training-log.md`、`$host/engine/penguin-logs/` | 私有训练回执、决策记录和运行轨迹，不能随 Skill 交付 |
| `$host/selection.json`、`$host/agent_state.tar.gz` | 复测前确定的唯一状态摘要和可移植技能目录压缩包 |
| `$host/measurements/locked-train/target/` | 冻结后训练集复测，只用于测量 |
| `$train/state/skills/hle-solver/`、`$train/frozen.json` | 评测实际使用的技能、配套文件和冻结凭据 |
| `$out/test-rsiagent-v2/`、`$out/compare-rsiagent-v2.json` | 完整留出测试和初始状态逐题对照 |

## 5. 恢复和报告规则

- 学习阶段中断且未产生 `selection.json` 时，程序保存现场并停止自动重训。记录失败原因，确需新尝试时另建工作树与输出目录，避免覆盖或按测试结果择优。
- 已有 `selection.json` 时，重启相同命令校验并复用已锁定的状态。已有 `frozen.json` 时只重新核验训练，测试逐题续跑。指纹不符时先核查版本、配置和目录。
- 训练耗时分为连续会话和冻结复测，二者顺序发生。汇总中的合计口径还包含共享基线，`Incremental train tokens` 单列新增训练与复测的已知用量，不含共享基线和 Judge。部分缓存桶缺失时，费用按已知桶解释。
- 正式结果应同时列出基线、V1、V2 的正确数、分母、百分点变化、转对与转错、超时、失败、训练预算与实际开销。先审阅训练日志与冻结技能，再判断实现是否符合预期。
