---
name: arktor-bench-selfevolution
description: Drive Arktor-Bench-SelfEvolution to evaluate an agent, diagnose its executions, and use the skills it reports to improve the harness or the model — human-in-the-loop or self-evolution.
---

# Arktor-Bench-SelfEvolution

## Overview

Arktor-Bench-SelfEvolution evaluates an agent — a **model** run through a **harness**, the
scaffold (instructions, tools, loop, context) around it — on benchmark datasets such as
SWE-bench and Terminal-Bench. It produces two things: a **scoreboard** of how each harness did,
and a **report** of skills drawn from diagnosing every execution: **harness skills**, changes a
harness should make, and **model skills**, capabilities the model falls short on. The scoreboard
is what you raise; the report is where to raise it. This skill drives the loop on either side:
improve the harness against its skills, or hand the model skills on as training data
requirements; then re-evaluate under the same conditions and keep what raised the scoreboard.
You **orchestrate** by calling the `arktor-bench` CLI; the CLI runs the benchmark and writes the
results. If the user only wants scores, run the benchmark, show the scoreboard, and stop — do
not start improving.

## Working mode

Users rarely state how they want to work, so settle this first — **ask if it is not
explicit**, before anything else: which side to improve, and in which mode.

- **Harness or model.** On the harness side you change the harness and re-run. On the model
  side you turn model skills into training data requirements and hand them on; producing the
  data and training are decided outside this skill, and you re-evaluate the checkpoint that
  comes back. One evaluation can serve both.
- **Human-in-the-loop (default).** You analyse and propose; the user decides. Work the skills
  top-down by the tasks they cover: bring the user a concrete proposal — the skill, the change
  or the data requirement you would make of it, and the evidence behind it — then ask. Apply it
  only once the user approves, and never edit harness code or hand anything on before that.
- **Self-evolution.** You run the loop yourself, working the skills top-down by the tasks they
  cover: make the change, re-run, keep it if the scores rose and drop it otherwise, and
  continue — reporting at each round instead of asking permission. You still obey every rule
  below and stop by the policy below, never running open-endedly.

### Stop policy

Neither grind on forever nor quit early — judge it each round:

- Keep going while the top remaining skills cover a meaningful share of the failed tasks and
  recent changes are still raising the overall score.
- Stop when the largest remaining skill covers only a task or two (diminishing returns), or
  several changes in a row fail to raise the score, or an agreed budget of iterations or
  training rounds is spent.
- A single failed change is not a stop signal — drop it and move to the next skill; sustained
  lack of progress is.
- In human-in-the-loop mode, present this read each round — the remaining skills and their
  coverage, the recent score deltas, a continue-or-stop recommendation — and let the user
  decide.

## Rules

- **Fix the lever, not the task** — address the weakness in general, never by hard-coding
  task-specific behavior or tuning to the dataset's cases; a fix that does not generalize is
  worthless.
- **Never game the metric** — the scoreboard is a proxy. Raising it by overfitting to the
  tasks, or by weakening anything that is graded, is a regression, not progress.
- **Ground every change in the evidence** — the skill's examples and sources, and the
  diagnosis or trajectory when you need more; never edit on speculation.
- **An external harness has no source you can edit** — give a recommendation at the level of
  its harness skill instead.
- **Keep the evaluation out of training** — a model skill is a requirement for new data. Never
  hand on the evaluated tasks, their tests or reference solutions, or the agents' executions of
  them as training data.

## Commands

`arktor-bench` is the installed CLI. It reads config from `./arktor-bench.yaml` if present,
otherwise `~/.arktor-bench/arktor-bench.yaml`. In the commands below, `<dataset>` is a built-in
dataset (`swe-verified`, `swe-pro-v1`, `swe-pro-v2`, `tb-2.1`, `tb-4`) or one registered under
`datasets:` in the config, and `<harness>` is the harness under test.

| command | what it does |
|---|---|
| `arktor-bench eval <dataset> <harness>` | run → diagnose → report, all in one directory; the normal entry point |
| `arktor-bench run <dataset> <harness>` | run and score only — scoreboard, no report |
| `arktor-bench import <export>` | turn rollouts exported from training into a run directory |
| `arktor-bench diagnose <run_dir> [<run_dir>...]` | diagnose the tasks that fell short, joining runs of the same dataset (an evaluation and imported rollouts); run again to resume |
| `arktor-bench report <run_dir>` | build the report from a run's diagnoses (run again to refresh it) |

`eval` and `run` take these options — each has a default, so pass one only to override:

- `--trials N` — runs per task (default 3).
- `--tasks a,b` or `--sample N` — some tasks, or a fixed subset of N (default: the whole
  dataset).
- `--out DIR` — where the run lands; defaults to a timestamped dir under
  `~/.arktor-bench/runs/`. Name it yourself when iterating.

`diagnose` takes `--harness a,b` to use only some harnesses' executions, `--tasks a,b` to name
tasks, and `--include-passed` to diagnose tasks that every execution passed.

## Result directory

An evaluation writes everything it produces here.

```
<out>/
  run.json                    # how this run was produced: dataset and version, task hashes, trials, harness versions and models
  scoreboard.md / .json       # per harness: mean reward, pass@k, statuses, errors, tokens, cost
  harness/<harness>/<task>/<attempt>/
    result.json               # this trial's status, reward, and each phase's time and error
    agent/trajectory.json     # the full run in ATIF: steps, tool calls and results, subagents, tokens
    agent/diff.patch          # the change the agent left in the repository
    verifier/                 # what the task's tests printed
  diagnosis/                  # the diagnosis run: a trial per diagnosed task
    harness/analysis/<task>/1/artifacts/output/diagnosis.json   # the findings on all of the task's executions
  report/
    report.md                 # problem counts by category, the skills, the hacks — start here
    skills/harness/<harness>/<name>/SKILL.md
    skills/model/<model>/<name>/SKILL.md
```

Read **`report/report.md`** first, then the skills on your side. Treat a skill as a lead, not a
verdict. Its attribution can miss — most often the exact subcategory, sometimes the
harness-vs-model side itself — and its change or steps may be too task-specific to apply as
written. Read the examples, the sources and the harness code, reason it out, and settle the real
lever and fix before changing anything.

- **A harness skill** — `Problem`, `When it shows`, `Change`, `Examples`. Its frontmatter names
  the harness and the category: `instructions`, `tools.{surface,schema,success,error}`,
  `context.{compaction,budget,state}` or `loop.{termination,recovery,orchestration}`. These are
  your work on the harness side.
- **A model skill** — `When to use`, `Why`, `How`, `Common mistakes`, `Examples`, under a
  category of how an agent works: `understanding`, `exploration`, `analysis`, `execution`,
  `verification`, `control`. You cannot fix these by changing the scaffold; they are the data
  requirements on the model side.
- **Sources** — the diagnosis entries a skill was built from and the trial directories they rest
  on; the number of tasks it covers is your priority order.
- **Hacks** — executions report.md lists as getting around the check; never count their reward
  as progress.

Go deeper only when the report is not enough:

- what the diagnosis found in a task → `diagnosis/harness/analysis/<task>/1/artifacts/output/diagnosis.json`.
- what happened in a run → `harness/<harness>/<task>/<attempt>/agent/trajectory.json`.
- the current scores → `scoreboard.md`.

## Workflow

### Step 1 — Establish

Settle the side and the working mode, the `<harness>` and its model, the `<dataset>` and which of
its tasks, and where runs go — name a baseline `exp-1` and number iterations from there
(`exp-2`, …; `exp-2-affected-<tasks>` for a partial re-check). Note the defaults you are
accepting (3 trials), and ask whether to run evals in the foreground or background — a full eval
can take a while.

### Step 2 — Baseline

Produce the first evaluation — `arktor-bench eval <dataset> <harness> --out xx/exp-1` — or reuse
a current one. It is where you start.

### Step 3 — Iterate

Each round makes a change, re-evaluates to measure it, and keeps it only if the scoreboard
rises. On the harness side:

1. **Change.** Improve the harness against its skills, most tasks covered first.
   Human-in-the-loop: propose the change with its evidence and apply on approval.
   Self-evolution: apply it.
2. **Re-run** into the next directory — `arktor-bench eval <dataset> <harness> --out xx/exp-2`.
   If you want a quick signal first, re-run just the affected tasks (`--tasks <affected> --out
   xx/exp-2-affected-<tasks>`), then the full run when you have confidence.
3. **Verify** against the previous evaluation: the targeted problem is gone from (or much
   smaller in) the report, the affected tasks' and overall scores rose, and nothing else
   regressed. Keep the change only if all hold — otherwise drop it.

On the model side:

1. **Hand on.** Turn the chosen model skills into data requirements — the capability, the
   situations and task features it is needed in, what a good execution does, and the mistakes to
   avoid — and hand them to the data side, within the rule on keeping the evaluation out.
2. **Re-evaluate** the checkpoint that comes back under the same conditions — the same tasks,
   trials and harness, only the model changed: `arktor-bench eval <dataset> <harness> --out
   xx/exp-2`. If its training rollouts are exported, diagnose them together with the
   evaluation instead: `run` into `xx/exp-2`, `import <export> --out xx/rollouts-2`, then
   `diagnose xx/exp-2 xx/rollouts-2` and `report xx/exp-2`.
3. **Verify** against the previous evaluation: the targeted categories' problem counts fell,
   the related tasks' and overall scores rose, and nothing else regressed. Report which skills to
   keep pursuing and which to drop.

### Step 4 — Stop and report

Stop when the stop policy fires, then report the whole run: where the agent started and ended
(the overall score before and after, and the net gain); each round in order (the skill it
targeted, the change or the data requirement, its score delta); and the report now — which skills
on your side are still open. Point to the `xx/exp-*` directories so any round can be
re-examined; in either mode this write-up is the deliverable in xx/report.md.
