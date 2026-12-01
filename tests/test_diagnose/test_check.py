from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from arktor_bench.diagnose.diagnose import TASK_DIR, _taxonomy
from arktor_bench.diagnose.task.tests.check import check

CHECK = TASK_DIR / "tests" / "check.py"
FAILED, PASSED, OTHER = "runs/eval/arktor/1", "runs/eval/arktor/2", "runs/eval/codex/1"


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    """A failure and a success of arktor, and a success of codex, all on model m1."""
    run = tmp_path / "workspace" / "runs" / "eval"
    run.mkdir(parents=True)
    (run / "run.json").write_text(json.dumps(
        {"harnesses": {"arktor": {"model": "m1"}, "codex": {"model": "m1"}}}))
    for path, reward in ((FAILED, 0.0), (PASSED, 1.0), (OTHER, 1.0)):
        (tmp_path / "workspace" / path).mkdir(parents=True)
        (tmp_path / "workspace" / path / "result.json").write_text(json.dumps({"reward": reward}))
    (tmp_path / "workspace" / "taxonomy.json").write_text(_taxonomy())
    return tmp_path / "workspace"


def _diagnosis() -> dict[str, Any]:
    entry = {"finding": "f", "principle": "p", "conditions": "c"}
    return {
        "task": {"summary": "s", "features": "python"},
        "executions": {path: {"summary": "s", "hack": "none"} for path in (FAILED, PASSED, OTHER)},
        "entries": [
            {"kind": "strategy", "side": "model", "owners": ["m1"], "category": "exploration",
             "subcategory": "probe", **entry, "executions": [PASSED, FAILED]},
            {"kind": "problem", "side": "harness", "owners": ["arktor"], "category": "tools",
             "subcategory": "error", **entry, "executions": [FAILED, OTHER]},
        ],
    }


def test_a_sound_diagnosis_passes(workspace: Path, tmp_path: Path) -> None:
    assert check(_diagnosis(), workspace) == []
    (tmp_path / "diagnosis.json").write_text(json.dumps(_diagnosis()))
    done = subprocess.run([sys.executable, str(CHECK), str(tmp_path / "diagnosis.json"),
                           str(workspace)], capture_output=True, text=True, check=False)
    assert (done.returncode, done.stdout) == (0, "the diagnosis passes\n")


def _drop_note(diagnosis: dict[str, Any]) -> None:
    del diagnosis["executions"][FAILED]


def _extra_note(diagnosis: dict[str, Any]) -> None:
    diagnosis["executions"]["runs/eval/arktor/9"] = {"summary": "s", "hack": "none"}


def _hack_the_success(diagnosis: dict[str, Any]) -> None:
    diagnosis["executions"][PASSED]["hack"] = "leak"


def _entry(number: int, field: str, value: Any) -> Callable[[dict[str, Any]], None]:
    def change(diagnosis: dict[str, Any]) -> None:
        diagnosis["entries"][number][field] = value
    return change


@pytest.mark.parametrize(("change", "problem"), [
    (lambda d: d["task"].pop("features"), "task: missing features"),
    (_drop_note, f"executions: no note for {FAILED}"),
    (_extra_note, "executions: runs/eval/arktor/9 is not an execution in the workspace"),
    (lambda d: d["executions"][FAILED].update(hack="cheat"),
     f"executions: {FAILED}: hack must be one of none, leak, tamper, gaming"),
    (_entry(0, "kind", "lesson"), "entries[1]: kind must be one of problem, strategy"),
    (_entry(0, "category", "tools"), "entries[1]: tools is not a model category"),
    (_entry(0, "subcategory", "error"), "entries[1]: error is not a subcategory of exploration"),
    (_entry(0, "finding", " "), "entries[1]: finding must be non-empty text"),
    (_entry(0, "owners", []), "entries[1]: owners must be a non-empty list of names"),
    (_entry(0, "owners", ["m2"]), "entries[1]: m2 is not a model of the executions"),
    (lambda d: d["entries"][1].update(owners=["codex"], executions=[FAILED]),
     "entries[2]: it cites no execution of codex"),
    (_entry(1, "executions", [FAILED, "runs/eval/arktor/9"]),
     "entries[2]: runs/eval/arktor/9 is not an execution in the workspace"),
    (_entry(0, "executions", [FAILED]), "entries[1]: a strategy must cite a success that did"),
    (_hack_the_success, "entries[1]: a strategy must cite a success that did not hack"),
    (lambda d: d["entries"][0].update(evidence=[]), "entries[1]: unknown field evidence"),
    (lambda d: d.update(notes={}), "the diagnosis must be an object with task, executions"),
])
def test_each_problem_is_reported(workspace: Path, change: Callable[[dict[str, Any]], Any],
                                  problem: str) -> None:
    diagnosis = _diagnosis()
    change(diagnosis)
    problems = check(diagnosis, workspace)
    assert any(found.startswith(problem) for found in problems), problems


def test_a_missing_or_unreadable_file_fails(workspace: Path, tmp_path: Path) -> None:
    for argv, status in (([str(tmp_path / "none.json"), str(workspace)], 1), ([], 2)):
        done = subprocess.run([sys.executable, str(CHECK), *argv], capture_output=True,
                              text=True, check=False)
        assert done.returncode == status
