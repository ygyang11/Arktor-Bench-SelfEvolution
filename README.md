<h2 align="center">Arktor-Bench-SelfEvolution</h2>

<p align="center">
  <a href="https://github.com/ygyang11/Arktor-Bench-SelfEvolution/actions/workflows/ci.yml"><img src="https://github.com/ygyang11/Arktor-Bench-SelfEvolution/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%2B-blue" alt="Python 3.11+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green" alt="License: MIT"></a>
  <a href="README_ZH.md"><img src="https://img.shields.io/badge/%F0%9F%93%84_%E4%B8%AD%E6%96%87%E6%96%87%E6%A1%A3-click-lightgrey" alt="中文文档"></a>
</p>

Arktor-Bench-SelfEvolution is a framework for evaluating and improving **agents**:
a model run through a harness. It separates task scoring from trajectory-based
diagnosis, providing comparable results and evidence to guide the next changes to
both the **harness** and the **model**.

<p align="center"><code>run → diagnose → report</code></p>

## Features

### Evaluation capabilities

- **Benchmark evaluation.** Run SWE-bench Verified, SWE-bench Pro, Terminal-Bench,
  and your own tasks, each scored by its own tests, with repeated trials.

- **Trajectory-based diagnosis.** An agent judge examines all executions of a task
  together, contrasting successes with failures across harnesses, models, and
  imported training rollouts, and attributes each finding to the harness or the model.

- **Skills for harness and model.** Induce the findings into skills: changes each
  harness should make, and capabilities the model lacks, ready to become training
  data requirements.

- **Harness comparisons.** Evaluate Arktor, Codex CLI, Claude Code, mini-swe-agent,
  and custom Arktor SDK methods on the same tasks under the same conditions.

### Framework design

- **Datasets.** Load built-in and your own datasets by name in the Harbor task
  format, fetched and pinned to a version on first use.

- **Execution.** Run each trial in its task's own container, with the harness
  mounted from a cached toolchain, restricted network access, and time and
  concurrency limits.

- **Records.** Keep each run's conditions, results, unified trajectories, diffs,
  and test output, so that runs resume, compare, and feed diagnosis.

## Getting started

### Installation

Install from source in your Python environment:

```bash
git clone https://github.com/ygyang11/Arktor-Bench-SelfEvolution.git
cd Arktor-Bench-SelfEvolution
python -m pip install -e ".[dev]"
```

Datasets on the Harbor hub are fetched through the
[Harbor CLI](https://github.com/harbor-framework/harbor). Check a dataset's tasks
locally, without a model API or Docker:

```bash
uv tool install harbor==0.26.0
arktor-bench validate tb-2.1
```

### Configuration

Create a user configuration from the repository root:

```bash
mkdir -p ~/.arktor-bench
cp arktor-bench.example.yaml ~/.arktor-bench/arktor-bench.yaml
```

For project-specific settings, place `arktor-bench.yaml` in the working directory;
the CLI gives this file priority.

Set `analysis` to the model that diagnoses, through Bench's own Arktor, and writes
reports. Set `run.judge` to an OpenAI-compatible endpoint that supports
`json_schema` if your tasks' tests use an LLM judge:

```yaml
run:
  judge:
    model: "__SET_JUDGE_MODEL__"
    base_url: "__SET_BASE_URL__"
    api_key: "__SET_API_KEY__"
analysis:
  provider: openai        # or anthropic
  model: "__SET_ANALYSIS_MODEL__"
  base_url: "__SET_BASE_URL__"
  api_key: "__SET_API_KEY__"
```

Configure the harnesses you intend to evaluate, including their models and
authentication, under `harness`. See
[arktor-bench.example.yaml](arktor-bench.example.yaml) for the supported settings.

### Execution environment

With Docker running, each trial runs in its task's container, built or pulled on
first use. Harness toolchains are downloaded once into `~/.arktor-bench/harnesses/`
and mounted read-only, so task images stay unchanged. Set `run.remove_images` to
free disk space during a large run.

## CLI

From the repository root, run the complete pipeline on the bundled smoke task,
registered as `smoke` in the example configuration:

```bash
arktor-bench eval smoke arktor --trials 1
```

Use comma-separated names to compare harnesses, such as `arktor,codex,claude_code`.

| Command | Purpose |
| --- | --- |
| `validate <dataset>` | Check every task; list the unsupported and invalid ones. |
| `download <dataset>` | Fetch a dataset into the cache ahead of a run. |
| `run <dataset> <harnesses>` | Execute tasks and score them with their tests. |
| `import <export>` | Turn rollouts exported from training into a run. |
| `diagnose <run_dir>...` | Diagnose the tasks that fell short, across one or more runs. |
| `report <run_dir>` | Induce skills for each harness and the model from the diagnoses. |
| `eval <dataset> <harnesses>` | Run, diagnose, and report together. |

To check a dataset end to end, run its reference solutions with
`arktor-bench run <dataset> oracle`, and `arktor-bench run <dataset> nop`, which does
nothing, to see its tests fail without them. Run `arktor-bench --help` for CLI usage.

## Datasets and extension

### Use your own tasks

Write tasks in the [Harbor task format](https://harborframework.com/docs/tasks),
using the [bundled task](packs/test/T001_todo_cli/) as a starting point: an
`instruction.md`, a `task.toml`, an `environment/`, tests that write the reward,
and optionally a reference solution.

Register a directory of tasks under `datasets:` in your configuration, then check
it with `arktor-bench validate <dataset>` before evaluating it.

### Connect and extend harnesses

Built-in [harness adapters](arktor_bench/harness/) support Arktor, Codex CLI,
Claude Code, and mini-swe-agent, each turning its own session records into a
unified trajectory. Extend the adapters and [configuration](arktor_bench/config.py)
to connect other harnesses, or adapt execution, diagnosis, and reporting to your
own experiments.

Custom Arktor SDK methods can also be evaluated through the
[SDK adapter](arktor_bench/harness/arktor_sdk.py).

## Citation

To cite Arktor-Bench-SelfEvolution, use the entry below or
[CITATION.cff](CITATION.cff).

```bibtex
@software{arktor_bench,
  author = {{ygyang11}},
  title  = {Arktor-Bench-SelfEvolution},
  url    = {https://github.com/ygyang11/Arktor-Bench-SelfEvolution}
}
```

## License

Released under the [MIT License](LICENSE).
