from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from arktor_bench.config import HarnessInvocation
from arktor_bench.harness.oracle import Oracle
from arktor_bench.models.result import AgentPhase, ErrorInfo, Phase, TrialResult
from arktor_bench.models.task import EnvironmentSpec, TaskSpec
from arktor_bench.records.layout import record_run, trial_dir
from arktor_bench.records.scoreboard import _pass_at_k, summary, write_scoreboard
from arktor_bench.trajectory.atif import FinalMetrics

_T = datetime(2026, 11, 24, tzinfo=UTC)


def _agent(seconds: int, kind: str | None = None, prompt: int | None = None) -> AgentPhase:
    return AgentPhase(started_at=_T, finished_at=_T + timedelta(seconds=seconds),
                      error=ErrorInfo(kind=kind, message=kind) if kind else None,
                      metrics=FinalMetrics(total_prompt_tokens=prompt, total_steps=4)
                      if prompt is not None else None)


@pytest.fixture
def run(tmp_path: Path) -> Path:
    """Two tasks, three attempts each, of which five have a result."""
    out = tmp_path / "run"
    tasks = []
    for task_id in ("t1", "t2"):
        (tmp_path / task_id).mkdir()
        tasks.append(TaskSpec(id=task_id, dir=tmp_path / task_id, instruction="Do it.",
                              environment=EnvironmentSpec(image="org/img:1")))
    record_run(out, dataset="demo", version="2", tasks=tasks,
               harnesses={"oracle": Oracle(HarnessInvocation())}, trials=3, judge=None)
    pulled = Phase(started_at=_T, finished_at=_T,
                   error=ErrorInfo(kind="image_pull_failed", message="no such image"))
    results = {
        ("t1", 1): TrialResult(agent=_agent(10, prompt=100), reward=1.0),
        ("t1", 2): TrialResult(agent=_agent(30, prompt=300), reward=0.0),
        ("t1", 3): TrialResult(environment=pulled),
        ("t2", 1): TrialResult(agent=_agent(50, kind="timeout")),          # no reward: 0
    }
    for (task, attempt), result in results.items():
        trial = trial_dir(out, "oracle", task, attempt)
        trial.mkdir(parents=True)
        (trial / "result.json").write_text(result.model_dump_json())
    return out


def test_the_board_counts_and_averages_the_counted_trials(run: Path) -> None:
    board = write_scoreboard(run).harnesses["oracle"]
    assert (board.trials, board.statuses) == (
        4, {"completed": 2, "env_error": 1, "agent_timeout": 1})
    assert board.errors == {"image_pull_failed": 1, "timeout": 1}
    assert board.rewards == {"t1": [1.0, 0.0], "t2": [0.0]}
    assert board.mean_reward == 0.25                      # the mean of 0.5 and 0
    assert board.pass_at_k == {}                          # t2 has one counted trial
    usage = board.usage
    assert (usage.prompt_tokens, usage.steps, usage.cost_usd, usage.agent_sec) == (
        200, 4, None, 30)


def test_both_files_are_written_and_the_summary_is_a_line(run: Path) -> None:
    board = write_scoreboard(run)
    assert (run / "scoreboard.json").is_file()
    markdown = (run / "scoreboard.md").read_text()
    assert "demo@2, 3 trials per task\n" in markdown
    assert "| oracle | 4 | 0.250 | - | 200 | - | - | - | 4.0 | 30s |" in markdown
    assert "| t1 | 0.500 (2) |" in markdown and "| t2 | 0.000 (1) |" in markdown
    assert summary(board) == ("oracle: 4 trials (completed 2, env_error 1, agent_timeout 1), "
                              "mean reward 0.250 over 2 tasks")


def test_pass_at_k_is_unbiased_and_only_for_rewards_of_0_and_1() -> None:
    passes = _pass_at_k([[1.0, 0.0, 0.0, 1.0], [0.0] * 4, [1.0] * 5, []])
    assert list(passes) == [2, 4]                         # up to the fewest, 4
    assert passes[2] == pytest.approx((5 / 6 + 0 + 1) / 3)
    assert passes[4] == pytest.approx(2 / 3)
    assert _pass_at_k([[0.5, 1.0], [1.0, 1.0]]) == {}
