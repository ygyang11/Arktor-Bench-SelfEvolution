from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
import typer
from pydantic import ValidationError
from typer.testing import CliRunner

import arktor_bench.cli as cli
from arktor_bench.cli import app
from arktor_bench.config import BenchConfig
from arktor_bench.models.result import RunAborted
from arktor_bench.records.layout import read_run

runner = CliRunner()


@pytest.fixture
def smoke(monkeypatch: pytest.MonkeyPatch, tmp_pack: Path) -> Path:
    cfg = BenchConfig(datasets={"smoke": {"path": str(tmp_pack)}})
    monkeypatch.setattr(cli, "get_config", lambda: cfg)
    return tmp_pack


def test_validate_reports_dataset(smoke: Path) -> None:
    result = runner.invoke(app, ["validate", "smoke"])
    assert result.exit_code == 0
    assert "validate: smoke tasks=1 skipped=0 invalid=0" in result.stdout


def test_validate_fails_on_an_invalid_task(smoke: Path) -> None:
    (smoke / "T001_min" / "instruction.md").unlink()
    result = runner.invoke(app, ["validate", "smoke"])
    assert result.exit_code == 1
    assert "FAIL T001_min: missing instruction.md" in result.stdout


def test_unknown_dataset_is_a_bad_parameter(smoke: Path) -> None:
    result = runner.invoke(app, ["download", "nope"], env={"COLUMNS": "200"})
    assert result.exit_code != 0
    assert "unknown dataset 'nope'" in result.output


def test_builtin_dataset_needs_no_config(monkeypatch: pytest.MonkeyPatch, tmp_pack: Path) -> None:
    def no_config() -> BenchConfig:
        raise SystemExit("no arktor-bench.yaml")

    monkeypatch.setattr(cli, "get_config", no_config)
    monkeypatch.setattr("arktor_bench.datasets.loader.fetch", lambda name, source: tmp_pack)
    result = runner.invoke(app, ["download", "swe-verified"])
    assert result.exit_code == 0
    assert "download: swe-verified@2" in result.stdout


def test_run_rejects_unknown_harness(smoke: Path) -> None:
    result = runner.invoke(app, ["run", "smoke", "bogus"], env={"COLUMNS": "200"})
    assert result.exit_code != 0
    assert "unknown harness 'bogus'" in result.output


@pytest.mark.parametrize("harness", ["arktor,", ",arktor", "arktor,,codex"])
def test_run_rejects_empty_harness_name(harness: str, tmp_path: Path) -> None:
    out = tmp_path / "run"
    with pytest.raises(typer.BadParameter, match="empty name"):
        cli._run("smoke", harness, "", None, 1, out)
    assert not out.exists()


def test_run_rejects_duplicate_harness_name(tmp_path: Path) -> None:
    out = tmp_path / "run"
    with pytest.raises(typer.BadParameter, match="duplicate harness"):
        cli._run("smoke", "arktor, arktor", "", None, 1, out)
    assert not out.exists()


def test_run_rejects_invalid_arktor_sdk_name_before_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = BenchConfig(harness={"arktor_sdk": {}})
    monkeypatch.setattr(cli, "get_config", lambda: cfg)
    out = tmp_path / "run"
    with pytest.raises(typer.BadParameter, match="invalid harness name"):
        cli._run("smoke", "arktor_sdk.a.b", "", None, 1, out)
    assert not out.exists()


def test_config_validation_error_is_not_reported_as_bad_parameter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValidationError) as caught:
        BenchConfig(extra_field=True)

    def invalid_config() -> BenchConfig:
        raise caught.value

    monkeypatch.setattr(cli, "get_config", invalid_config)
    out = tmp_path / "run"
    with pytest.raises(ValidationError):
        cli._run("smoke", "arktor", "", None, 1, out)
    assert not out.exists()


def test_run_hands_the_selected_tasks_to_the_runner(
    smoke: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from arktor_bench.run import runner as run_mod

    cfg = BenchConfig(
        datasets={"smoke": {"path": str(smoke)}},
        harness={"arktor_sdk": {"comagent": {"command": ["python", "-m", "baselines.comagent"],
                                             "record_file": "~/.comagent/record.jsonl"}}},
    )
    calls: list[dict[str, Any]] = []

    async def fake_run(tasks: list[Any], harnesses: dict[str, Any], **kwargs: Any) -> list[Any]:
        calls.append({"tasks": [t.id for t in tasks], "harnesses": list(harnesses), **kwargs})
        return []

    monkeypatch.setattr(cli, "get_config", lambda: cfg)
    monkeypatch.setattr(run_mod, "run", fake_run)
    out = tmp_path / "run"
    assert cli._run("smoke", "arktor_sdk.comagent", "", None, 2, out) == out
    assert calls == [{"tasks": ["T001_min"], "harnesses": ["arktor_sdk.comagent"], "trials": 2,
                      "out": out, "config": cfg.run}]
    record = read_run(out)                         # written before the trials start
    assert (record.dataset, list(record.tasks), record.trials) == ("smoke", ["T001_min"], 2)
    assert record.harnesses["arktor_sdk.comagent"]["command"] == ["python", "-m",
                                                                  "baselines.comagent"]
    assert (out / "scoreboard.json").is_file() and (out / "scoreboard.md").is_file()


def test_run_reports_an_aborted_run(smoke: Path, tmp_path: Path,
                                    monkeypatch: pytest.MonkeyPatch) -> None:
    from arktor_bench.run import runner as run_mod

    async def aborted(*args: Any, **kwargs: Any) -> list[Any]:
        raise RunAborted("codex: invalid API key")

    monkeypatch.setattr(run_mod, "run", aborted)
    result = runner.invoke(app, ["run", "smoke", "oracle", "--out", str(tmp_path / "run")])
    assert result.exit_code == 1
    assert "run: aborted: codex: invalid API key" in result.output


def test_run_refuses_an_output_of_another_run(smoke: Path, tmp_path: Path) -> None:
    out = tmp_path / "run"
    out.mkdir()
    (out / "run.json").write_text(json.dumps(
        {"dataset": "other", "version": None, "tasks": {}, "trials": 1, "harnesses": {}}))
    result = runner.invoke(app, ["run", "smoke", "oracle", "--out", str(out)])
    assert result.exit_code == 1
    assert "has a run under other conditions" in result.output
    assert "dataset: other before, smoke now" in result.output


def test_import_turns_an_export_into_a_run(smoke: Path, tmp_path: Path) -> None:
    export = tmp_path / "export"
    rollout = export / "T001_min" / "1"
    (rollout / "agent" / "sessions" / ".arktor-bench").mkdir(parents=True)
    shutil.copy(Path(__file__).parent / "test_harness" / "fixtures" / "mini_swe_agent"
                / "mini.traj.json", rollout / "agent" / "sessions" / ".arktor-bench")
    (rollout / "result.json").write_text(json.dumps({"reward": 1.0, "agent": {
        "started_at": "2026-11-24T10:00:00Z", "finished_at": "2026-11-24T10:05:00Z"}}))
    (export / "meta.json").write_text(json.dumps(
        {"dataset": "smoke", "harness": "mini_swe_agent", "model": "m", "version": "2.4.6"}))
    result = runner.invoke(app, ["import", str(export), "--out", str(tmp_path / "run")])
    assert result.exit_code == 0, result.output
    assert "mini_swe_agent: 1 trials (completed 1), mean reward 1.000 over 1 tasks" in result.output
    (export / "meta.json").unlink()
    result = runner.invoke(app, ["import", str(export), "--out", str(tmp_path / "again")])
    assert result.exit_code == 1
    assert "import: cannot import" in result.output and "no meta.json" in result.output


def test_run_rejects_unknown_task(smoke: Path) -> None:
    result = runner.invoke(app, ["run", "smoke", "oracle", "--tasks", "T999_nope"],
                           env={"COLUMNS": "200"})
    assert result.exit_code != 0
    assert "cannot select T999_nope" in result.output


def test_diagnose_rejects_non_run_dir(smoke: Path, tmp_path: Path) -> None:
    result = runner.invoke(app, ["diagnose", str(tmp_path)])
    assert result.exit_code == 1
    assert "is not a run directory: it has no readable run.json" in result.output


def test_diagnose_hands_on_its_options_and_reports_the_diagnosis_run(
        smoke: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from arktor_bench.diagnose import diagnose as diagnose_mod
    asked: dict[str, Any] = {}

    async def fake(run_dirs: list[Path], **options: Any) -> Path:
        asked.update(runs=run_dirs, **{k: v for k, v in options.items() if k != "config"})
        out = tmp_path / "eval" / "diagnosis"
        out.mkdir(parents=True)
        (out / "run.json").write_text(json.dumps({"dataset": "smoke", "version": None,
                                                  "tasks": {}, "trials": 1, "harnesses": {}}))
        return out

    monkeypatch.setattr(diagnose_mod, "diagnose", fake)
    result = runner.invoke(app, ["diagnose", str(tmp_path / "eval"), str(tmp_path / "rl"),
                                 "--harness", "arktor,codex", "--tasks", "A", "--include-passed"])
    assert result.exit_code == 0, result.output
    assert asked == {"runs": [tmp_path / "eval", tmp_path / "rl"], "harnesses": ["arktor", "codex"],
                     "tasks": ["A"], "include_passed": True}
    assert (tmp_path / "eval" / "diagnosis" / "scoreboard.json").is_file()


def test_report_needs_a_diagnosis_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg = BenchConfig(analysis={"model": "judge", "base_url": "https://relay.example.com/v1"})
    monkeypatch.setattr(cli, "get_config", lambda: cfg)
    result = runner.invoke(app, ["report", str(tmp_path)])
    assert result.exit_code == 1
    assert "has no diagnosis run; run diagnose first" in result.output


def _eval_config(monkeypatch: pytest.MonkeyPatch, smoke: Path, *,
                 analysis: bool = True) -> list[str]:
    """A config with the smoke dataset, a runner that records each run instead of running it,
    and the list it records into."""
    from arktor_bench.run import runner as run_mod
    cfg = BenchConfig(datasets={"smoke": {"path": str(smoke)}},
                      analysis={"model": "judge", "base_url": "https://relay.example.com/v1"}
                      if analysis else None)
    steps: list[str] = []

    async def fake_run(*args: Any, **kwargs: Any) -> list[Any]:
        steps.append("run")
        return []

    monkeypatch.setattr(cli, "get_config", lambda: cfg)
    monkeypatch.setattr(run_mod, "run", fake_run)
    return steps


def test_eval_needs_analysis_before_it_runs(smoke: Path, tmp_path: Path,
                                            monkeypatch: pytest.MonkeyPatch) -> None:
    steps = _eval_config(monkeypatch, smoke, analysis=False)
    result = runner.invoke(app, ["eval", "smoke", "oracle", "--out", str(tmp_path / "run")])
    assert result.exit_code != 0 and steps == []
    assert "diagnose and report need `analysis`" in result.output


def test_eval_stops_after_the_run_when_nothing_fell_short(
        smoke: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from arktor_bench.diagnose import diagnose as diagnose_mod
    from arktor_bench.report import report as report_mod
    steps = _eval_config(monkeypatch, smoke)

    async def nothing(*args: Any, **kwargs: Any) -> Path:
        raise diagnose_mod.NothingToDiagnose("no task to diagnose: all passed")

    async def no_report(*args: Any, **kwargs: Any) -> list[Path]:
        steps.append("report")
        return []

    monkeypatch.setattr(diagnose_mod, "diagnose", nothing)
    monkeypatch.setattr(report_mod, "report", no_report)
    result = runner.invoke(app, ["eval", "smoke", "oracle", "--out", str(tmp_path / "run")])
    assert result.exit_code == 0, result.output
    assert steps == ["run"]
    assert "eval: no task to diagnose: all passed; stopping after the run" in result.output


def test_eval_runs_diagnose_and_report_in_one_directory(
        smoke: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from arktor_bench.diagnose import diagnose as diagnose_mod
    from arktor_bench.report import report as report_mod
    steps = _eval_config(monkeypatch, smoke)
    out = tmp_path / "run"

    async def diagnosed(run_dirs: list[Path], **options: Any) -> Path:
        steps.append(f"diagnose {[d.name for d in run_dirs]}")
        (out / "diagnosis").mkdir()
        (out / "diagnosis" / "run.json").write_text(json.dumps(
            {"dataset": "smoke", "version": None, "tasks": {}, "trials": 1, "harnesses": {}}))
        return out / "diagnosis"

    async def reported(run_dir: Path, **options: Any) -> list[Path]:
        steps.append(f"report {run_dir.name}")
        return []

    monkeypatch.setattr(diagnose_mod, "diagnose", diagnosed)
    monkeypatch.setattr(report_mod, "report", reported)
    result = runner.invoke(app, ["eval", "smoke", "oracle", "--trials", "2", "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert steps == ["run", "diagnose ['run']", "report run"]
    assert read_run(out).trials == 2
    assert f"report: 0 skills -> {out / 'report'}" in result.output