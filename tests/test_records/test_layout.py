from __future__ import annotations

from pathlib import Path

import pytest

from arktor_bench.config import HarnessInvocation
from arktor_bench.harness.base import AgentCommand, AgentContext, AgentOutput, Harness
from arktor_bench.models.result import RunAborted
from arktor_bench.models.task import EnvironmentSpec, TaskSpec
from arktor_bench.records.layout import read_result, read_run, record_run, trial_dir


class _Echo(Harness):
    name = "echo"
    default_version = "1.0"

    def command(self, ctx: AgentContext) -> AgentCommand:
        return AgentCommand(["echo"])

    def parse(self, agent_dir: Path) -> AgentOutput:
        return AgentOutput(trajectory=None)


def _task(root: Path, task_id: str, text: str = "Do it.") -> TaskSpec:
    task_dir = root / "tasks" / task_id
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "instruction.md").write_text(text)
    return TaskSpec(id=task_id, dir=task_dir, instruction=text,
                    environment=EnvironmentSpec(image="org/img:1"))


def _record(out: Path, tasks: list[TaskSpec], harnesses: dict[str, Harness], *,
            version: str | None = "2", trials: int = 1, judge: str | None = None) -> None:
    record_run(out, dataset="demo", version=version, tasks=tasks, harnesses=harnesses,
               trials=trials, judge=judge)


def test_record_run_writes_the_conditions(tmp_path: Path) -> None:
    out = tmp_path / "run"
    _record(out, [_task(tmp_path, "t1")],
            {"echo": _Echo(HarnessInvocation(model="m", args=["--fast"],
                                             env_vars={"TOKEN": "secret"})),
             "sdk": _Echo(HarnessInvocation(command=["python", "-m", "pipeline"]))}, judge="j")
    record = read_run(out)
    assert (record.dataset, record.version, record.trials, record.judge) == ("demo", "2", 1, "j")
    assert len(record.tasks["t1"]) == 12
    assert record.harnesses == {
        "echo": {"version": "1.0", "model": "m", "args": ["--fast"]},
        "sdk": {"version": "1.0", "model": "", "args": [], "command": ["python", "-m", "pipeline"]},
    }
    assert "secret" not in (out / "run.json").read_text()


def test_running_again_adds_harnesses_tasks_and_trials(tmp_path: Path) -> None:
    out, t1 = tmp_path / "run", _task(tmp_path, "t1")
    _record(out, [t1], {"a": _Echo(HarnessInvocation())})
    _record(out, [t1, _task(tmp_path, "t2")], {"b": _Echo(HarnessInvocation())}, trials=3)
    _record(out, [t1], {"a": _Echo(HarnessInvocation())}, trials=2)
    record = read_run(out)
    assert (sorted(record.tasks), sorted(record.harnesses), record.trials) == (
        ["t1", "t2"], ["a", "b"], 3)


def test_running_again_under_other_conditions_lists_every_mismatch(tmp_path: Path) -> None:
    out = tmp_path / "run"
    tasks = [_task(tmp_path, "t1"), _task(tmp_path, "t2"), _task(tmp_path, "t3")]
    _record(out, tasks, {"a": _Echo(HarnessInvocation(model="m1"))})
    changed = [_task(tmp_path, t.id, "Do it differently.") for t in tasks[:2]]
    with pytest.raises(RunAborted) as raised:
        _record(out, changed, {"a": _Echo(HarnessInvocation(model="m2"))}, version="3",
                judge="j")
    assert str(raised.value).splitlines() == [
        f"{out} has a run under other conditions:",
        "  version: 2 before, 3 now",
        "  judge: None before, j now",
        "  a model: m1 before, m2 now",
        "  changed tasks: t1 and 1 more",
    ]
    assert read_run(out).version == "2"                    # left as it was


def test_an_unreadable_run_json_stops_the_run(tmp_path: Path) -> None:
    out = tmp_path / "run"
    out.mkdir()
    (out / "run.json").write_text("{cut off")
    with pytest.raises(RunAborted, match="run.json is unreadable"):
        _record(out, [_task(tmp_path, "t1")], {"a": _Echo(HarnessInvocation())})


def test_a_directory_with_files_but_no_run_json_is_left_alone(tmp_path: Path) -> None:
    out = tmp_path / "old"
    (out / "a" / "t1" / "1").mkdir(parents=True)              # e.g. a run of an earlier format
    with pytest.raises(RunAborted, match="is not empty and has no run.json"):
        _record(out, [_task(tmp_path, "t1")], {"a": _Echo(HarnessInvocation())})
    assert not (out / "run.json").exists()
    (tmp_path / "empty").mkdir()                              # an empty one is fine
    _record(tmp_path / "empty", [_task(tmp_path, "t1")], {"a": _Echo(HarnessInvocation())})
    assert (tmp_path / "empty" / "run.json").is_file()


def test_read_result_is_none_without_a_valid_result(tmp_path: Path) -> None:
    trial = trial_dir(tmp_path, "a", "t1", 2)
    assert trial == tmp_path / "harness" / "a" / "t1" / "2"
    assert read_result(trial) is None
    trial.mkdir(parents=True)
    (trial / "result.json").write_text("{cut off")
    assert read_result(trial) is None
    (trial / "result.json").write_text('{"reward": 1.0}')
    result = read_result(trial)
    assert result is not None and (result.status, result.reward) == ("completed", 1.0)
