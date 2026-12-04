<h2 align="center">Arktor-Bench-SelfEvolution</h2>

<p align="center">
  <a href="https://github.com/ygyang11/Arktor-Bench-SelfEvolution/actions/workflows/ci.yml"><img src="https://github.com/ygyang11/Arktor-Bench-SelfEvolution/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%2B-blue" alt="Python 3.11+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green" alt="许可证：MIT"></a>
  <a href="README.md"><img src="https://img.shields.io/badge/%F0%9F%93%84_English-click-lightgrey" alt="English"></a>
</p>

Arktor-Bench-SelfEvolution 是一个用于评估和改进 **Agent**（经由 Harness 运行的模型）的框架。
任务评分与执行轨迹诊断相互独立，提供可比较的结果，并为 **Harness** 和 **模型** 的后续改进提供依据。

<p align="center"><code>run → diagnose → report</code></p>

## 特性

### 评估能力

- **基准评测。** 运行 SWE-bench Verified、SWE-bench Pro、Terminal-Bench 及自有任务，
  由各题自带的测试评分，可重复多次。

- **执行轨迹诊断。** Agent Judge 把同一道题的全部执行放在一起分析，
  在不同 Harness、模型和导入的训练 rollout 之间对照成败，把每个发现归因到 Harness 或模型。

- **两侧的 Skill。** 把诊断发现归纳为 Skill：各 Harness 应做的修改，
  以及模型欠缺的能力，后者可直接转为训练数据需求。

- **Harness 对比。** 在相同任务、相同条件下评估 Arktor、Codex CLI、Claude Code、
  mini-swe-agent 及自定义 Arktor SDK 方法。

### 框架设计

- **数据集。** 按名称加载内置和自有的 Harbor 格式数据集，首次使用时下载并固定版本。

- **执行。** 每个 trial 在题目自己的容器中运行，Harness 从缓存的工具链挂载，
  可限制网络，可配置运行时限与并发数。

- **记录。** 保存每次运行的条件、结果、统一格式的执行轨迹、diff 与测试输出，
  支持续跑、对比和后续诊断。

## 快速开始

### 安装

在 Python 环境中从源码安装：

```bash
git clone https://github.com/ygyang11/Arktor-Bench-SelfEvolution.git
cd Arktor-Bench-SelfEvolution
python -m pip install -e ".[dev]"
```

Harbor hub 上的数据集通过 [Harbor CLI](https://github.com/harbor-framework/harbor) 下载。
在本地校验数据集的任务，无需调用模型 API 或启动 Docker：

```bash
uv tool install harbor==0.26.0
arktor-bench validate tb-2.1
```

### 配置

在仓库根目录执行以下命令，创建用户配置文件：

```bash
mkdir -p ~/.arktor-bench
cp arktor-bench.example.yaml ~/.arktor-bench/arktor-bench.yaml
```

如需单独配置某个项目，可在工作目录放置 `arktor-bench.yaml`，CLI 会优先读取此文件。

在 `analysis` 中配置诊断（经由 Bench 自带的 Arktor）和报告所用的模型。
若题目的测试使用 LLM judge，在 `run.judge` 中配置支持 `json_schema` 的 OpenAI 兼容服务：

```yaml
run:
  judge:
    model: "__SET_JUDGE_MODEL__"
    base_url: "__SET_BASE_URL__"
    api_key: "__SET_API_KEY__"
analysis:
  provider: openai        # 或 anthropic
  model: "__SET_ANALYSIS_MODEL__"
  base_url: "__SET_BASE_URL__"
  api_key: "__SET_API_KEY__"
```

在 `harness` 下配置待评估的 Harness，包括模型和认证信息。
完整配置见 [arktor-bench.example.yaml](arktor-bench.example.yaml)。

### 执行环境

启动 Docker 后，每个 trial 在题目自己的容器中运行，镜像在首次使用时构建或拉取。
Harness 的工具链只下载一次，存放在 `~/.arktor-bench/harnesses/`，以只读方式挂载，
题目镜像保持不变。大规模运行时可打开 `run.remove_images` 释放磁盘空间。

## CLI

在仓库根目录，用已配置的 Harness 对内置 smoke test 任务运行完整流程
（示例配置中注册为 `smoke`）：

```bash
arktor-bench eval smoke arktor --trials 1
```

使用逗号分隔的名称比较多个 Harness，例如 `arktor,codex,claude_code`。

| 命令 | 用途 |
| --- | --- |
| `validate <dataset>` | 校验每道题，列出不支持和无效的题目。 |
| `download <dataset>` | 在运行前把数据集下载到缓存。 |
| `run <dataset> <harnesses>` | 运行任务，并用题目的测试评分。 |
| `import <export>` | 把训练导出的 rollout 转为运行目录。 |
| `diagnose <run_dir>...` | 诊断一个或多个运行中未拿满分的题。 |
| `report <run_dir>` | 从诊断归纳出各 Harness 和模型的 Skill。 |
| `eval <dataset> <harnesses>` | 连续执行运行、诊断与报告。 |

如需端到端检查数据集，可用 `arktor-bench run <dataset> oracle` 运行参考解，再用什么都不做的
`arktor-bench run <dataset> nop` 确认没有参考解时测试不通过。
使用 `arktor-bench --help` 查看 CLI 用法。

## 数据集与扩展

### 使用自有任务

按 [Harbor 任务格式](https://harborframework.com/docs/tasks) 编写任务，
可参考仓库内的[测试任务](packs/test/T001_todo_cli/)：包含 `instruction.md`、`task.toml`、
`environment/`、写出 reward 的测试，以及可选的参考解。

在配置的 `datasets:` 下注册任务目录，评估前通过 `arktor-bench validate <dataset>` 校验。

### 接入与扩展 Harness

内置 [Harness adapter](arktor_bench/harness/) 支持 Arktor、Codex CLI、Claude Code 与
mini-swe-agent，各自把会话记录转为统一格式的执行轨迹。
可扩展 adapter 和[配置](arktor_bench/config.py)接入其他 Harness，
也可根据实验需要调整任务执行、诊断和报告组件。

自定义 Arktor SDK 方法也可通过 [SDK adapter](arktor_bench/harness/arktor_sdk.py) 进行评估。

## 引用

引用 Arktor-Bench-SelfEvolution 时，可使用以下条目或 [CITATION.cff](CITATION.cff)。

```bibtex
@software{arktor_bench,
  author = {{ygyang11}},
  title  = {Arktor-Bench-SelfEvolution},
  url    = {https://github.com/ygyang11/Arktor-Bench-SelfEvolution}
}
```

## 许可证

本项目采用 [MIT License](LICENSE)。
