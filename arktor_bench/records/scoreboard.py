"""A run's results per harness, written next to run.json as scoreboard.json and
scoreboard.md."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from math import comb
from pathlib import Path

from pydantic import BaseModel

from arktor_bench.models.result import COUNTED, TrialResult
from arktor_bench.records.layout import RunRecord, read_result, read_run, trial_dir
from arktor_bench.utils.files import write_atomic
from arktor_bench.utils.progress import duration


class Usage(BaseModel):
    """Means per counted trial, over the trials that report each; None if none does."""

    prompt_tokens: float | None = None
    completion_tokens: float | None = None
    cached_tokens: float | None = None
    cost_usd: float | None = None
    steps: float | None = None
    agent_sec: float | None = None


class HarnessBoard(BaseModel):
    trials: int                               # those with a result
    statuses: dict[str, int]
    errors: dict[str, int]                    # error kinds, of any phase
    mean_reward: float | None                 # the mean of the task means; None if none counted
    pass_at_k: dict[int, float]               # when every counted reward is 0 or 1
    usage: Usage
    rewards: dict[str, list[float]]           # task -> its counted trials' rewards, missing as 0


class Scoreboard(BaseModel):
    harnesses: dict[str, HarnessBoard]


def write_scoreboard(run_dir: Path) -> Scoreboard:
    """Read run.json and each trial's result.json; write scoreboard.json and scoreboard.md."""
    record = read_run(run_dir)
    board = Scoreboard(harnesses={name: _board(_results(run_dir, record, name))
                                  for name in record.harnesses})
    write_atomic(run_dir / "scoreboard.json", board.model_dump_json(indent=2) + "\n")
    write_atomic(run_dir / "scoreboard.md", _render(record, board))
    return board


def summary(board: Scoreboard) -> str:
    """A line per harness for the terminal: trials by status, the mean reward, pass@k."""
    lines = []
    for name, harness in board.harnesses.items():
        statuses = ", ".join(f"{status} {n}" for status, n in harness.statuses.items())
        tasks = sum(1 for rewards in harness.rewards.values() if rewards)
        passes = "".join(f", pass@{k} {p:.3f}" for k, p in harness.pass_at_k.items())
        lines.append(f"{name}: {harness.trials} trials ({statuses}), mean reward "
                     f"{_number(harness.mean_reward, '.3f')} over {tasks} tasks{passes}")
    return "\n".join(lines)


def _results(run_dir: Path, record: RunRecord, harness: str) -> list[tuple[str, TrialResult]]:
    """Each of the harness's trials that has a result, with its task."""
    found = []
    for task in record.tasks:
        for attempt in range(1, record.trials + 1):
            result = read_result(trial_dir(run_dir, harness, task, attempt))
            if result is not None:
                found.append((task, result))
    return found


def _board(results: list[tuple[str, TrialResult]]) -> HarnessBoard:
    rewards: dict[str, list[float]] = {task: [] for task, _ in results}
    counted = []
    for task, result in results:
        if result.status in COUNTED:
            rewards[task].append(result.reward or 0.0)
            counted.append(result)
    means = [sum(r) / len(r) for r in rewards.values() if r]
    errors = Counter(phase.error.kind for _, result in results
                     for phase in (result.environment, result.setup, result.agent,
                                   result.collect, result.verify)
                     if phase is not None and phase.error is not None)
    return HarnessBoard(
        trials=len(results),
        statuses=dict(Counter(result.status for _, result in results).most_common()),
        errors=dict(errors.most_common()),
        mean_reward=sum(means) / len(means) if means else None,
        pass_at_k=_pass_at_k(rewards.values()),
        usage=_usage(counted),
        rewards=rewards,
    )


def _pass_at_k(rewards: Iterable[list[float]]) -> dict[int, float]:
    """pass@k for k of 2, 4, 8, ... and 5, 10, 15, ... up to the fewest counted trials of a
    task, estimated without bias. Only when every counted reward is 0 or 1."""
    tasks = [r for r in rewards if r]
    if not tasks or any(reward not in (0.0, 1.0) for r in tasks for reward in r):
        return {}
    fewest = min(len(r) for r in tasks)
    ks = set(range(5, fewest + 1, 5))
    k = 2
    while k <= fewest:
        ks.add(k)
        k *= 2
    return {k: sum(_pass(len(r), int(sum(r)), k) for r in tasks) / len(tasks) for k in sorted(ks)}


def _pass(n: int, c: int, k: int) -> float:
    """The chance that k of n trials, c of which pass, include a pass."""
    return 1.0 if n - c < k else 1 - comb(n - c, k) / comb(n, k)


def _usage(results: list[TrialResult]) -> Usage:
    agents = [r.agent for r in results if r.agent is not None]
    metrics = [a.metrics for a in agents if a.metrics is not None]
    return Usage(
        prompt_tokens=_mean(m.total_prompt_tokens for m in metrics),
        completion_tokens=_mean(m.total_completion_tokens for m in metrics),
        cached_tokens=_mean(m.total_cached_tokens for m in metrics),
        cost_usd=_mean(m.total_cost_usd for m in metrics),
        steps=_mean(m.total_steps for m in metrics),
        agent_sec=_mean((a.finished_at - a.started_at).total_seconds() for a in agents),
    )


def _mean(values: Iterable[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return sum(present) / len(present) if present else None


def _render(record: RunRecord, board: Scoreboard) -> str:
    """The run's conditions, then tables: an overview, statuses, errors and tasks."""
    names = list(board.harnesses)
    dataset = f"{record.dataset}@{record.version}" if record.version else record.dataset
    judge = f", judge {record.judge}" if record.judge else ""
    overview = [[name, str(b.trials), _number(b.mean_reward, ".3f"),
                 ", ".join(f"pass@{k} {p:.3f}" for k, p in b.pass_at_k.items()) or "-",
                 _number(b.usage.prompt_tokens, ",.0f"),
                 _number(b.usage.completion_tokens, ",.0f"),
                 _number(b.usage.cached_tokens, ",.0f"), _number(b.usage.cost_usd, ".2f"),
                 _number(b.usage.steps, ".1f"),
                 "-" if b.usage.agent_sec is None else duration(b.usage.agent_sec)]
                for name, b in board.harnesses.items()]
    lines = ["# Scoreboard", "", f"{dataset}, {record.trials} trials per task{judge}", "",
             *_table(["harness", "trials", "mean reward", "pass@k", "prompt tokens",
                      "completion tokens", "cached tokens", "cost (USD)", "steps", "agent time"],
                     overview)]
    lines += _counts("Statuses", {name: b.statuses for name, b in board.harnesses.items()})
    lines += _counts("Errors", {name: b.errors for name, b in board.harnesses.items()})
    tasks = [[task, *(_task_score(board.harnesses[name].rewards.get(task, [])) for name in names)]
             for task in sorted(record.tasks)]
    lines += ["", "## Tasks", "", "Mean reward over the counted trials, and how many.", "",
              *_table(["task", *names], tasks)]
    return "\n".join(lines) + "\n"


def _counts(title: str, counts: dict[str, dict[str, int]]) -> list[str]:
    """A table of how often each key occurs per harness, or nothing if none does."""
    keys = sorted({key for per_harness in counts.values() for key in per_harness})
    if not keys:
        return []
    rows = [[name, *(str(per_harness.get(key, 0)) for key in keys)]
            for name, per_harness in counts.items()]
    return ["", f"## {title}", "", *_table(["harness", *keys], rows)]


def _task_score(rewards: list[float]) -> str:
    return f"{sum(rewards) / len(rewards):.3f} ({len(rewards)})" if rewards else "-"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *("| " + " | ".join(row) + " |" for row in rows)]


def _number(value: float | None, spec: str) -> str:
    return "-" if value is None else format(value, spec)
