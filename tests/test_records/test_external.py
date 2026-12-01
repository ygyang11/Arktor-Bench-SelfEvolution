from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from arktor_bench.config import BenchConfig
from arktor_bench.models.result import RunAborted
from arktor_bench.records.external import import_export
from arktor_bench.records.layout import read_result, read_run, trial_dir

MINI = Path(__file__).parents[1] / "test_harness" / "fixtures" / "mini_swe_agent" / "mini.traj.json"
_AGENT = {"started_at": "2026-11-24T10:00:00Z", "finished_at": "2026-11-24T10:05:00Z"}


def _rollout(export: Path, name: str, *, reward: float | None = 1.0, session: bool = True,
             result: dict[str, object] | None = None) -> Path:
    """A mini-swe-agent rollout as an export holds it: result.json, and its trajectory file
    where Bench copies it from $HOME."""
    rollout = export / name
    (rollout / "agent").mkdir(parents=True)
    body = {"reward": reward, "agent": _AGENT} if result is None else result
    (rollout / "result.json").write_text(json.dumps(body))
    if session:
        sessions = rollout / "agent" / "sessions" / ".arktor-bench"
        sessions.mkdir(parents=True)
        shutil.copy(MINI, sessions / "mini.traj.json")
    return rollout


@pytest.fixture
def export(tmp_path: Path) -> Path:
    export = tmp_path / "export"
    export.mkdir()
    (export / "meta.json").write_text(json.dumps(
        {"dataset": "demo", "harness": "mini_swe_agent", "model": "qwen-step-120",
         "version": "2.4.6", "note": {"step": 120}}))
    rollout = _rollout(export, "T001_min/1")
    (rollout / "agent" / "diff.patch").write_text("diff --git a/x b/x\n")
    (rollout / "verifier").mkdir()
    (rollout / "verifier" / "test-stdout.txt").write_text("1 failed\n")
    return export


@pytest.fixture
def config(tmp_pack: Path) -> BenchConfig:
    return BenchConfig(datasets={"demo": {"path": str(tmp_pack)}})


def test_an_export_becomes_a_run_directory(export: Path, config: BenchConfig,
                                           tmp_path: Path) -> None:
    out = tmp_path / "run"
    import_export(export, out, config=config)
    record = read_run(out)
    assert (record.dataset, record.version, record.trials, list(record.tasks)) == (
        "demo", None, 1, ["T001_min"])
    assert record.harnesses == {"mini_swe_agent": {"version": "2.4.6", "model": "qwen-step-120",
                                                   "args": []}}
    assert record.origin == {"from": str(export.resolve()), "note": {"step": 120}}
    trial = trial_dir(out, "mini_swe_agent", "T001_min", 1)
    result = read_result(trial)
    assert result is not None and (result.status, result.reward) == ("completed", 1.0)
    assert result.agent is not None and result.agent.metrics is not None    # from the session
    assert (trial / "agent" / "trajectory.json").is_file()
    assert (trial / "agent" / "diff.patch").read_text() == "diff --git a/x b/x\n"
    assert (trial / "verifier" / "test-stdout.txt").read_text() == "1 failed\n"


def test_every_problem_is_listed_before_anything_is_written(export: Path, config: BenchConfig,
                                                            tmp_path: Path) -> None:
    _rollout(export, "nope/1")
    _rollout(export, "T001_min/0")
    _rollout(export, "T001_min/2", result={"reward": 1.0})
    _rollout(export, "T001_min/3", session=False)
    (export / "T001_min" / "4").mkdir()
    out = tmp_path / "run"
    with pytest.raises(ValueError) as raised:
        import_export(export, out, config=config)
    assert str(raised.value).splitlines() == [
        f"cannot import {export}:",
        "  T001_min/0: the directory is not an attempt: a number from 1",
        "  T001_min/2: result.json has no agent phase",
        "  T001_min/3: no trajectory: agent/ has neither trajectory.json nor the session "
        "mini_swe_agent leaves",
        "  T001_min/4: no result.json",
        "  nope/1: the dataset has no task nope",
    ]
    assert not out.exists()


def test_importing_again_adds_only_what_is_new(export: Path, config: BenchConfig,
                                               tmp_path: Path) -> None:
    out = tmp_path / "run"
    import_export(export, out, config=config)
    first = trial_dir(out, "mini_swe_agent", "T001_min", 1) / "result.json"
    before = first.stat().st_mtime_ns
    given = _rollout(export, "T001_min/2", reward=0.0, session=False)
    shutil.copy(trial_dir(out, "mini_swe_agent", "T001_min", 1) / "agent" / "trajectory.json",
                given / "agent" / "trajectory.json")              # an ATIF trajectory instead
    import_export(export, out, config=config)
    assert first.stat().st_mtime_ns == before
    second = read_result(trial_dir(out, "mini_swe_agent", "T001_min", 2))
    assert second is not None and second.reward == 0.0
    assert read_run(out).trials == 2


def test_an_import_does_not_mix_with_another_origin(export: Path, config: BenchConfig,
                                                    tmp_path: Path) -> None:
    out = tmp_path / "run"
    import_export(export, out, config=config)
    meta = json.loads((export / "meta.json").read_text())
    (export / "meta.json").write_text(json.dumps({**meta, "note": {"step": 240}}))
    with pytest.raises(RunAborted, match="origin: "):
        import_export(export, out, config=config)


@pytest.mark.parametrize(("meta", "message"), [
    (None, "no meta.json"),
    ({"dataset": "demo", "harness": "oracle", "model": "m", "version": "1"},
     "no parser for harness 'oracle'"),
    ({"dataset": "demo", "harness": "codex", "model": "m"}, "invalid .*meta.json: version: "),
])
def test_the_meta_must_name_a_harness_bench_parses(export: Path, config: BenchConfig,
                                                   tmp_path: Path, meta: dict[str, str] | None,
                                                   message: str) -> None:
    if meta is None:
        (export / "meta.json").unlink()
    else:
        (export / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match=message):
        import_export(export, tmp_path / "run", config=config)
