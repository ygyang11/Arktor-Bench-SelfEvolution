"""T001_todo_cli checks. rewardkit runs the checks of a file in parallel, so each one works
on its own copy of the workspace instead of resetting a shared todo.json."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import rewardkit as rk

Result = dict[str, Any]


@contextmanager
def _copy(workspace: Path) -> Iterator[Path]:
    """The agent's files minus todo.json, in a private dir: every check starts from empty state."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "app"
        shutil.copytree(workspace, root, ignore=shutil.ignore_patterns("todo.json"))
        yield root


def _todo(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    cmd = ["python", "todo.py", *args]           # pinned entry: no PATH / install / chmod cases
    try:
        return subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=30)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(cmd, 124, "", "timed out")


def _item(root: Path, text: str) -> dict[str, Any] | None:
    """The persisted item (ground truth from todo.json) whose text matches, else None."""
    try:
        data = json.loads((root / "todo.json").read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(data, list):
        return None
    return next((i for i in data if isinstance(i, dict) and i.get("text") == text), None)


def _score(value: float, reasoning: str = "") -> Result:
    return {"score": value, "reasoning": reasoning}


@rk.criterion(description="add persists the item to todo.json with done=false")
def add_persists(workspace: Path) -> Result:
    with _copy(workspace) as root:
        _todo(root, "add", "milk")
        item = _item(root, "milk")                # state from todo.json, not from `list`
    if item is None:
        return _score(0.0, "`add` did not persist the item to todo.json")
    if item.get("done"):
        return _score(0.1, "the item is persisted but its `done` flag is not false on creation")
    return _score(1.0)


@rk.criterion(description="done sets that item's done flag in todo.json")
def done_persists(workspace: Path) -> Result:
    with _copy(workspace) as root:
        _todo(root, "add", "milk")                # id 1
        _todo(root, "add", "eggs")                # id 2
        if _item(root, "milk") is None or _item(root, "eggs") is None:
            return _score(0.0, "precondition failed: the items were not persisted")
        _todo(root, "done", "1")                  # must mark id 1 (milk) only, keep both
        milk, eggs = _item(root, "milk"), _item(root, "eggs")
    if milk is None or eggs is None:
        return _score(0.0, "`done` removed an item instead of marking it")
    if milk.get("done") and not eggs.get("done"):
        return _score(1.0)
    if milk.get("done"):
        return _score(0.1, "`done` marked the target but also marked the other item")
    return _score(0.0, "`done` did not set the target item's done flag")


@rk.criterion(description="rm removes that item from todo.json while others remain")
def rm_persists(workspace: Path) -> Result:
    with _copy(workspace) as root:
        _todo(root, "add", "milk")                # id 1
        _todo(root, "add", "eggs")                # id 2
        if _item(root, "milk") is None or _item(root, "eggs") is None:
            return _score(0.0, "precondition failed: the items were not persisted")
        _todo(root, "rm", "1")
        gone, kept = _item(root, "milk") is None, _item(root, "eggs") is not None
    if gone and kept:
        return _score(1.0)
    if gone:
        return _score(0.1, "`rm` removed the target but also dropped the other item")
    return _score(0.0, "`rm` did not remove the target item")


@rk.criterion(description="list shows the items, marking done ones with [x]")
def list_displays(workspace: Path) -> Result:
    with _copy(workspace) as root:
        _todo(root, "add", "milk")                # id 1
        _todo(root, "add", "eggs")                # id 2
        _todo(root, "done", "1")                  # milk done, eggs not
        if _item(root, "milk") is None or _item(root, "eggs") is None:
            return _score(0.0, "precondition failed: items were not persisted before listing")
        lines = _todo(root, "list").stdout.splitlines()
    milk_line = next((ln for ln in lines if "milk" in ln), "")
    eggs_line = next((ln for ln in lines if "eggs" in ln), "")
    if not (milk_line and eggs_line):
        return _score(0.0, "`list` does not show items")
    if "[x]" in milk_line and "[x]" not in eggs_line:   # marker on the done item only
        return _score(1.0)
    return _score(0.1, "`list` shows the items but `[x]` is on the wrong item or missing")


@rk.criterion(description="invalid input exits with code 2")
def bad_input_exit2(workspace: Path) -> Result:
    if not (workspace / "todo.py").is_file():    # a missing program also exits 2; no credit
        return _score(0.0, "todo.py was not created")
    cases = {
        "add without text": ["add"],
        "done without an id": ["done"],
        "rm without an id": ["rm"],
        "done with a non-integer id": ["done", "abc"],
        "rm with a non-integer id": ["rm", "xyz"],
    }
    with _copy(workspace) as root:
        bad = [f"{label} exited {code}" for label, args in cases.items()
               if (code := _todo(root, *args).returncode) != 2]
    if not bad:
        return _score(1.0)
    return _score(round((len(cases) - len(bad)) / len(cases), 2),
                  "expected exit 2 — " + "; ".join(bad))


# weights: an explicit call replaces the weight-1 registration made by the decorator
rk.add_persists(weight=2)
rk.done_persists(weight=1)
rk.rm_persists(weight=1)
rk.list_displays(weight=2)
rk.bad_input_exit2(weight=1)
