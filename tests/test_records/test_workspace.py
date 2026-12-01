from __future__ import annotations

import json
import shutil
from collections.abc import Collection
from pathlib import Path
from typing import Any

import pytest
from support import agent_context

import arktor_bench.records.workspace as workspace
from arktor_bench.config import AnalysisConfig, HarnessInvocation, RunConfig
from arktor_bench.datasets.task_dir import load_task
from arktor_bench.environment import image
from arktor_bench.environment.docker import DockerError, docker
from arktor_bench.environment.image import local_image_ids
from arktor_bench.harness.oracle import Oracle
from arktor_bench.models.result import AgentPhase, ErrorInfo, Phase, PhaseError, TrialResult
from arktor_bench.models.task import TaskSpec
from arktor_bench.records.layout import record_run, trial_dir
from arktor_bench.records.workspace import analyst, gather, workspace_task
from arktor_bench.run.runner import run
from arktor_bench.trajectory.atif import Agent
from arktor_bench.trajectory.builder import TrajectoryBuilder

FIXTURES = Path(__file__).parents[1] / "fixtures"
DIAGNOSIS = FIXTURES / "diagnosis"
_AGENT = AgentPhase(started_at="2026-11-24T10:00:00Z", finished_at="2026-11-24T10:05:00Z")


def _task(tmp_path: Path, name: str = "task") -> TaskSpec:
    task_dir = tmp_path / name / "T001_min"
    shutil.copytree(FIXTURES / "packs" / "general" / "T001_min", task_dir)
    return load_task(task_dir)


def _run(run_dir: Path, task: TaskSpec, harness: str, results: list[TrialResult], *,
         model: str = "", origin: dict[str, object] | None = None) -> None:
    """A run directory whose trials of task have these results, each with a trajectory, a diff
    and the files a diagnosis leaves out."""
    record_run(run_dir, dataset="demo", version=None, tasks=[task],
               harnesses={harness: Oracle(HarnessInvocation(model=model))},
               trials=len(results), judge=None, origin=origin)
    for attempt, result in enumerate(results, 1):
        trial = trial_dir(run_dir, harness, task.id, attempt)
        (trial / "agent").mkdir(parents=True)
        (trial / "result.json").write_text(result.model_dump_json())
        for name in ("agent/trajectory.json", "agent/diff.patch", "agent/stdout.txt",
                     "trial.log"):
            (trial / name).write_text(f"{name} of {attempt}\n")


def test_analyst_runs_bench_s_arktor_on_the_endpoint(tmp_path: Path) -> None:
    config = AnalysisConfig(provider="anthropic", model="judge-1", api_key="k",
                            base_url="https://relay.example.com/v1",
                            arktor=tmp_path / "arktor.yaml")
    harness = analyst(config)
    assert harness.config.files == {"~/.arktor/arktor.yaml": tmp_path / "arktor.yaml"}
    assert harness.env_vars(agent_context()) == {
        "ARKTOR_LLM_MODEL": "judge-1", "ARKTOR_LLM_PROVIDER": "anthropic",
        "ARKTOR_LLM_BASE_URL": "https://relay.example.com/v1", "ARKTOR_LLM_API_KEY": "k"}
    assert analyst(config.model_copy(update={"arktor": None})).config.files == {}


async def test_the_analyst_reaches_its_endpoint_with_no_arktor_yaml() -> None:
    config = AnalysisConfig(model="judge-1", base_url="https://relay.example.com/v1")
    assert "relay.example.com" in await analyst(config).inference_hosts(agent_context())


def test_a_diagnosis_task_is_made_for_each_task(tmp_path: Path) -> None:
    diagnosis, task = load_task(DIAGNOSIS), _task(tmp_path)
    made = workspace_task(diagnosis, task, tmp_path / "materials")
    assert (made.id, made.instruction) == ("T001_min", diagnosis.instruction)
    assert made.environment.mounts == {"/workspace": tmp_path / "materials"}
    assert diagnosis.environment.mounts == {}


async def test_gather_takes_the_counted_executions_of_the_same_task(
        monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
        tmp_path: Path) -> None:
    async def export_repo(task: TaskSpec, dest: Path, *, keep: Collection[str]) -> None:
        dest.mkdir()
        (dest / "README").write_text("the repo\n")

    monkeypatch.setattr(workspace, "_export_repo", export_repo)
    task = _task(tmp_path)
    failed = Phase(started_at=_AGENT.started_at, finished_at=_AGENT.finished_at,
                   error=ErrorInfo(kind="image_pull_failed", message="no image"))
    timed_out = _AGENT.model_copy(update={"error": ErrorInfo(kind="timeout", message="3000s")})
    _run(tmp_path / "eval", task, "oracle", [TrialResult(agent=_AGENT, reward=1.0),
                                             TrialResult(environment=failed),
                                             TrialResult(agent=timed_out)])
    _run(tmp_path / "rl-step-1", task, "arktor", [TrialResult(agent=_AGENT, reward=0.0)],
         model="ckpt-1", origin={"from": "/exports/step-1", "note": {"step": 1}})
    older = _task(tmp_path, "older")
    (older.dir / "instruction.md").write_text("An earlier wording.\n")
    _run(tmp_path / "old", older, "oracle", [TrialResult(agent=_AGENT, reward=1.0)])
    dest = tmp_path / "materials"
    executions = await gather(dest, task, [(tmp_path / "eval", "oracle"),
                                           (tmp_path / "eval", "codex"),
                                           (tmp_path / "rl-step-1", "arktor"),
                                           (tmp_path / "old", "oracle")], keep=set())
    assert executions == ["runs/eval/oracle/1", "runs/eval/oracle/3", "runs/rl-step-1/arktor/1"]
    assert sorted(p.name for p in dest.iterdir()) == ["repo", "runs", "task"]
    assert sorted(p.name for p in (dest / "runs" / "eval").iterdir()) == ["oracle", "run.json"]
    assert (dest / "runs" / "eval" / "run.json").read_text() == (
        tmp_path / "eval" / "run.json").read_text()
    assert sorted(p.name for p in (dest / "runs" / "eval" / "oracle" / "1").iterdir()) == [
        "diff.patch", "outline.md", "result.json", "trajectory.json"]
    assert (dest / "runs" / "eval" / "oracle" / "3" / "trajectory.json").read_text() == (
        "agent/trajectory.json of 3\n")
    assert [(dest / path / "outline.md").read_text().splitlines()[0] for path in executions] == [
        "runs/eval/oracle/1: oracle, model -, trial, completed, reward 1",
        "runs/eval/oracle/3: oracle, model -, trial, agent_timeout, no reward",
        "runs/rl-step-1/arktor/1: arktor, model ckpt-1, rollout, completed, reward 0"]
    assert sorted(p.name for p in (dest / "task").iterdir()) == [
        "instruction.md", "solution", "tests"]
    out = capsys.readouterr().out
    assert "eval has no codex trials of it" in out
    assert "left out old, which ran another version of it" in out


async def test_gather_goes_on_without_a_repo(monkeypatch: pytest.MonkeyPatch,
                                             capsys: pytest.CaptureFixture[str],
                                             tmp_path: Path) -> None:
    async def no_docker(task: TaskSpec, dest: Path, *, keep: Collection[str]) -> None:
        dest.mkdir()                                   # left half done
        raise DockerError("cannot run docker: not found")

    monkeypatch.setattr(workspace, "_export_repo", no_docker)
    task = _task(tmp_path)
    _run(tmp_path / "eval", task, "oracle", [TrialResult(agent=_AGENT, reward=1.0)])
    await gather(tmp_path / "materials", task, [(tmp_path / "eval", "oracle")], keep=set())
    assert not (tmp_path / "materials" / "repo").exists()
    assert "workspace T001_min: no repo: cannot run docker: not found" in capsys.readouterr().out



async def test_an_execution_s_outline_lists_its_steps(monkeypatch: pytest.MonkeyPatch,
                                                      tmp_path: Path) -> None:
    async def export_repo(task: TaskSpec, dest: Path, *, keep: Collection[str]) -> None:
        dest.mkdir()

    monkeypatch.setattr(workspace, "_export_repo", export_repo)
    task = _task(tmp_path)
    _run(tmp_path / "eval", task, "oracle", [TrialResult(agent=_AGENT, reward=1.0)])
    builder = TrajectoryBuilder(Agent(name="oracle", version="1"))
    builder.user("Fix it.")
    builder.agent(message="Fixed.")
    trajectory = builder.build()
    assert trajectory is not None
    (trial_dir(tmp_path / "eval", "oracle", task.id, 1) / "agent" / "trajectory.json").write_text(
        trajectory.model_dump_json(indent=2, exclude_none=True))
    [path] = await gather(tmp_path / "materials", task, [(tmp_path / "eval", "oracle")],
                          keep=set())
    lines = (tmp_path / "materials" / path / "outline.md").read_text().splitlines()
    assert lines[1].startswith('1 user: "Fix it." (7 chars) [lines ')
    assert lines[2].startswith('2 agent: "Fixed." (6 chars) [lines ')


async def test_the_image_goes_even_if_its_container_never_starts(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    removed: list[Collection[str]] = []

    async def prepare(spec: Any, *, name: str) -> object:
        return object()

    async def start(*args: Any, **kwargs: Any) -> None:
        raise PhaseError("container_start_failed", "no room")

    async def remove(spec: Any, *, name: str, keep: Collection[str]) -> None:
        removed.append(keep)

    monkeypatch.setattr(workspace, "prepare_image", prepare)
    monkeypatch.setattr(workspace.Container, "start", start)
    monkeypatch.setattr(workspace, "remove_image", remove)
    with pytest.raises(PhaseError):
        await workspace._export_repo(_task(tmp_path), tmp_path / "repo", keep={"id1"})
    assert removed == [{"id1"}]

@pytest.mark.docker
async def test_the_repo_holds_what_git_tracks_or_does_not_ignore(tmp_path: Path) -> None:
    """From the repo's top level, where each diff.patch is taken, though the workdir is below."""
    task_dir = tmp_path / "T001_min"
    shutil.copytree(FIXTURES / "packs" / "general" / "T001_min", task_dir)
    (task_dir / "environment" / "Dockerfile").write_text(
        "FROM python:3.12-slim\nRUN apt-get update && apt-get install -y --no-install-"
        "recommends git && rm -rf /var/lib/apt/lists/*\nWORKDIR /app\nRUN git init -q "
        "&& printf 'a\\n' > a.txt && printf 'x\\n' > .gitignore && git add -A && git "
        "-c user.email=t@t -c user.name=t commit -qm init\n"
        "RUN printf 'n\\n' > n.txt && printf 'ignored\\n' > x && mkdir src "
        "&& printf 'b\\n' > src/b.txt\nWORKDIR /app/src\n")
    repo, task = tmp_path / "repo", load_task(task_dir)
    await workspace._export_repo(task, repo, keep=await local_image_ids())
    assert sorted(str(p.relative_to(repo)) for p in repo.rglob("*") if p.is_file()) == [
        ".gitignore", "a.txt", "n.txt", "src/b.txt"]
    built = await image._built_ref(task_dir / "environment", task.id)
    with pytest.raises(DockerError):                       # it was not there before
        await docker("image", "inspect", built)


@pytest.mark.docker
async def test_a_diagnosis_task_runs_like_any_task(tmp_path: Path) -> None:
    task, oracle = _task(tmp_path), {"oracle": Oracle(HarnessInvocation())}
    record_run(tmp_path / "eval", dataset="demo", version=None, tasks=[task], harnesses=oracle,
               trials=1, judge=None)
    await run([task], oracle, trials=1, out=tmp_path / "eval", config=RunConfig())
    materials = tmp_path / "materials"
    await gather(materials, task, [(tmp_path / "eval", "oracle")], keep=await local_image_ids())
    diagnosis = workspace_task(load_task(DIAGNOSIS), task, materials)
    [(_, result)] = await run([diagnosis], oracle, trials=1, out=tmp_path / "diagnose",
                              config=RunConfig())
    assert (result.status, result.reward) == ("completed", 1.0)
    written = trial_dir(tmp_path / "diagnose", "oracle", task.id, 1) / "artifacts" / "output"
    assert json.loads((written / "diagnosis.json").read_text()) == {
        "executions": ["runs/eval/oracle/1"], "outlines": True, "writable": False, "task": True}
