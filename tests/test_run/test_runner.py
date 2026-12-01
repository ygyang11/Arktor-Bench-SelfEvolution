from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

import arktor_bench.run.runner as runner
from arktor_bench.config import HarnessInvocation, ModelEndpoint, RunConfig
from arktor_bench.datasets.task_dir import load_task
from arktor_bench.environment.docker import DockerError
from arktor_bench.harness.base import AgentCommand, AgentContext, AgentOutput, Harness
from arktor_bench.harness.oracle import Oracle
from arktor_bench.models.result import ErrorInfo, Phase, RunAborted, TrialResult
from arktor_bench.models.task import TaskSpec
from arktor_bench.run.runner import Job, execute, judge_env, plan, preflight, run
from arktor_bench.utils.progress import Progress

FIXTURE = Path(__file__).parents[1] / "fixtures" / "packs" / "general" / "T001_min"
_T = datetime(2026, 11, 24, tzinfo=UTC)


class _Echo(Harness):
    name = "echo"

    def command(self, ctx: AgentContext) -> AgentCommand:
        return AgentCommand(["echo"])

    def parse(self, agent_dir: Path) -> AgentOutput:
        return AgentOutput(trajectory=None)


def _tasks(*ids: str) -> list[TaskSpec]:
    task = load_task(FIXTURE)
    return [task.model_copy(update={"id": task_id}) for task_id in ids]


def _result(status: str = "completed", reward: float | None = 1.0) -> TrialResult:
    """A result with the given status, derived the way run_trial records it."""
    phase = Phase(started_at=_T, finished_at=_T)
    failed = Phase(started_at=_T, finished_at=_T, error=ErrorInfo(kind="x", message="x"))
    if status == "env_error":
        return TrialResult(environment=failed)
    if status == "verifier_error":
        return TrialResult(environment=phase, verify=failed)
    return TrialResult(environment=phase, reward=reward)


def _write(trial_dir: Path, text: str) -> None:
    trial_dir.mkdir(parents=True)
    (trial_dir / "result.json").write_text(text)


Fake = Callable[[TaskSpec, Path], Any]


def _fake_trials(monkeypatch: pytest.MonkeyPatch, fake: Fake) -> list[str]:
    """Run fake in place of run_trial, and return the labels of the trials started, in order."""
    started: list[str] = []

    async def run_trial(task: TaskSpec, harness: Harness, trial_dir: Path, *,
                        agent_timeout_sec: float, verifier_env: Mapping[str, str]) -> TrialResult:
        assert not trial_dir.exists()             # run_trial needs an empty place
        started.append(f"{task.id}/{trial_dir.name}")
        result: TrialResult = await fake(task, trial_dir)
        return result

    monkeypatch.setattr(runner, "run_trial", run_trial)
    monkeypatch.setattr(runner, "_RETRY_WAIT_SEC", 0.0)
    return started


def _jobs(tasks: list[TaskSpec], out: Path, trials: int = 1) -> list[Job]:
    jobs, _ = plan(tasks, {"echo": _Echo(HarnessInvocation())}, trials, out)
    return jobs


def test_plan_orders_attempts_over_tasks_and_keeps_what_is_done(tmp_path: Path) -> None:
    harnesses: dict[str, Harness] = {"a": _Echo(HarnessInvocation()),
                                     "b": _Echo(HarnessInvocation())}
    _write(tmp_path / "harness" / "a" / "t1" / "1", _result().model_dump_json())
    _write(tmp_path / "harness" / "b" / "t1" / "1", _result("env_error").model_dump_json())
    _write(tmp_path / "harness" / "a" / "t2" / "1", "{cut off")
    _write(tmp_path / "harness" / "b" / "t2" / "1", _result("verifier_error").model_dump_json())
    jobs, done = plan(_tasks("t1", "t2"), harnesses, 2, tmp_path)
    assert [job.label for job in jobs] == ["b t1 #1", "a t2 #1", "a t1 #2", "b t1 #2",
                                           "a t2 #2", "b t2 #2"]
    assert [(job.label, result.status) for job, result in done] == [
        ("a t1 #1", "completed"), ("b t2 #1", "verifier_error")]
    assert jobs[0].dir == tmp_path / "harness" / "b" / "t1" / "1"


async def test_trials_start_in_order_and_at_most_concurrency_at_once(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    running, most = 0, 0

    async def fake(task: TaskSpec, trial_dir: Path) -> TrialResult:
        nonlocal running, most
        running += 1
        most = max(most, running)
        await asyncio.sleep(0.01)
        running -= 1
        return _result()

    started = _fake_trials(monkeypatch, fake)
    jobs = _jobs(_tasks("t1", "t2", "t3", "t4", "t5"), tmp_path)
    with Progress(len(jobs)) as progress:
        results = await execute(jobs, concurrency=2, retries=0, verifier_env={},
                                remove_images=False, progress=progress)
    assert started == ["t1/1", "t2/1", "t3/1", "t4/1", "t5/1"]
    assert (most, len(results), progress.done) == (2, 5, 5)


async def test_a_rerun_status_is_retried_from_an_empty_directory(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    outcomes = {"t1": ["env_error", "model_error", "completed"], "t2": ["env_error"] * 3}

    async def fake(task: TaskSpec, trial_dir: Path) -> TrialResult:
        trial_dir.mkdir(parents=True)             # left behind for the next try to clear
        status = outcomes[task.id].pop(0)
        if status == "model_error":
            agent = {"started_at": _T, "finished_at": _T,
                     "error": {"kind": "rate_limited", "message": "429"}}
            return TrialResult.model_validate({"environment": _result().environment,
                                               "agent": agent})
        return _result(status)

    started = _fake_trials(monkeypatch, fake)
    jobs = _jobs(_tasks("t1", "t2"), tmp_path)
    with Progress(len(jobs)) as progress:
        results = await execute(jobs, concurrency=2, retries=2, verifier_env={},
                                remove_images=False, progress=progress)
    assert sorted(started) == ["t1/1"] * 3 + ["t2/1"] * 3
    assert sorted((job.task.id, result.status) for job, result in results) == [
        ("t1", "completed"), ("t2", "env_error")]          # retries used up: left for resume


async def test_run_aborted_cancels_the_running_trials(monkeypatch: pytest.MonkeyPatch,
                                                      tmp_path: Path) -> None:
    cancelled = []

    async def fake(task: TaskSpec, trial_dir: Path) -> TrialResult:
        if task.id == "t1":
            await asyncio.sleep(0.01)
            raise RunAborted("claude_code: invalid API key")
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled.append(task.id)
            raise
        return _result()

    started = _fake_trials(monkeypatch, fake)
    jobs = _jobs(_tasks("t1", "t2", "t3"), tmp_path)
    with Progress(len(jobs)) as progress, pytest.raises(RunAborted, match="invalid API key"):
        await execute(jobs, concurrency=2, retries=2, verifier_env={}, remove_images=False,
                      progress=progress)
    assert started[:2] == ["t1/1", "t2/1"]
    assert sorted(cancelled) == sorted(label.split("/")[0] for label in started[1:])   # not t1


async def test_a_crashed_trial_is_shown_and_not_recorded(monkeypatch: pytest.MonkeyPatch,
                                                         capsys: pytest.CaptureFixture[str],
                                                         tmp_path: Path) -> None:
    async def fake(task: TaskSpec, trial_dir: Path) -> TrialResult:
        if task.id == "t1":
            raise KeyError("a bug")
        return _result()

    _fake_trials(monkeypatch, fake)
    jobs = _jobs(_tasks("t1", "t2"), tmp_path)
    with Progress(len(jobs)) as progress:
        results = await execute(jobs, concurrency=1, retries=2, verifier_env={},
                                remove_images=False, progress=progress)
    assert [job.task.id for job, _ in results] == ["t2"]
    out = capsys.readouterr().out
    assert "echo t1 #1: crashed\nTraceback" in out and "KeyError: 'a bug'" in out
    assert "echo t1 #1: crashed, to be rerun on resume" in out


async def test_a_task_s_images_go_after_its_last_trial(monkeypatch: pytest.MonkeyPatch,
                                                       tmp_path: Path) -> None:
    removed: list[tuple[str, int]] = []
    started = _fake_trials(monkeypatch, lambda task, trial_dir: asyncio.sleep(0, _result()))

    async def local_image_ids() -> set[str]:
        return {"sha256:before"}

    async def remove_task_images(task: TaskSpec, *, keep: set[str]) -> None:
        assert keep == {"sha256:before"}
        removed.append((task.id, len(started)))

    monkeypatch.setattr(runner, "local_image_ids", local_image_ids)
    monkeypatch.setattr(runner, "remove_task_images", remove_task_images)
    jobs = _jobs(_tasks("t1", "t2"), tmp_path, trials=2)
    with Progress(len(jobs)) as progress:
        await execute(jobs, concurrency=1, retries=0, verifier_env={}, remove_images=True,
                      progress=progress)
    assert removed == [("t1", 3), ("t2", 4)]               # after t1 #2 and t2 #2


async def test_preflight_lists_every_problem(monkeypatch: pytest.MonkeyPatch,
                                             tmp_path: Path) -> None:
    async def no_docker(*args: str) -> str:
        raise DockerError("cannot run docker: not found")

    monkeypatch.setattr(runner, "docker", no_docker)
    monkeypatch.delenv("ARKTOR_TEST_UNSET", raising=False)
    tasks = [task.model_copy(update={"environment": task.environment.model_copy(
        update={"env_vars": {"TOKEN": "${ARKTOR_TEST_UNSET}"}})}) for task in _tasks("t1", "t2")]
    harness = _Echo(HarnessInvocation(files={"~/.tool/auth.json": tmp_path / "missing.json"}))
    jobs, _ = plan(tasks, {"echo": harness}, 1, tmp_path / "out")
    with pytest.raises(RunAborted) as raised:
        await preflight(jobs)
    assert str(raised.value).splitlines() == [
        "the run cannot start:",
        f"  echo: {tmp_path / 'missing.json'}, for ~/.tool/auth.json, does not exist",
        "  t1 and 1 more: environment variable ARKTOR_TEST_UNSET is not set",
        "  docker: cannot run docker: not found",
    ]


def test_judge_env_names_the_model_for_litellm_as_written() -> None:
    judge = ModelEndpoint(model="gpt-6.2-sol", base_url="https://relay.example.com/v1",
                          api_key="k")
    assert judge_env(judge) == {"REWARDKIT_JUDGE": "openai/gpt-6.2-sol",
                                "OPENAI_BASE_URL": "https://relay.example.com/v1",
                                "OPENAI_API_KEY": "k"}
    assert judge_env(None) == {}


@pytest.mark.docker
async def test_a_run_resumes_without_redoing_finished_trials(tmp_path: Path) -> None:
    harnesses: dict[str, Harness] = {"oracle": Oracle(HarnessInvocation())}
    first = await run([load_task(FIXTURE)], harnesses, trials=1, out=tmp_path, config=RunConfig())
    assert [(job.label, result.status, result.reward) for job, result in first] == [
        ("oracle T001_min #1", "completed", 1.0)]
    log = tmp_path / "harness" / "oracle" / "T001_min" / "1" / "trial.log"
    before = log.stat().st_mtime_ns
    again = await run([load_task(FIXTURE)], harnesses, trials=1, out=tmp_path, config=RunConfig())
    assert [result.status for _, result in again] == ["completed"]
    assert log.stat().st_mtime_ns == before
