"""Check a diagnosis against the workspace it came from: its fields and categories, a note for
every execution, and that what it cites exists. Usage: check.py DIAGNOSIS WORKSPACE. Prints
each problem; exits 1 if there is any. Needs only the standard library."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, NamedTuple

TAXONOMY = "taxonomy.json"             # in the workspace: each side's categories, and the hacks
_TASK = ("summary", "features")
_NOTE = ("summary", "hack")
_ENTRY = ("kind", "side", "owners", "category", "subcategory", "finding", "principle",
          "conditions", "executions")
_LISTS = ("owners", "executions")      # entry fields that list names; the others are text
_KINDS = ("problem", "strategy")


class _Execution(NamedTuple):
    """An execution in the workspace."""

    harness: str
    model: str
    reward: float | None


def check(diagnosis: Any, workspace: Path) -> list[str]:
    """Every problem with the diagnosis, a line each."""
    taxonomy = json.loads((workspace / TAXONOMY).read_text())
    executions = _executions(workspace)
    if not isinstance(diagnosis, dict) or sorted(diagnosis) != ["entries", "executions", "task"]:
        return ["the diagnosis must be an object with task, executions and entries"]
    problems = [f"task: {p}" for p in _fields(diagnosis["task"], _TASK)]
    notes = diagnosis["executions"]
    if not isinstance(notes, dict):
        notes = {}
        problems.append("executions must be an object")
    for path in sorted(executions.keys() - notes.keys()):
        problems.append(f"executions: no note for {path}")
    for path, note in notes.items():
        if path not in executions:
            problems.append(f"executions: {path} is not an execution in the workspace")
        found = _fields(note, _NOTE)
        if not found and note["hack"] not in taxonomy["hacks"]:
            found.append(f"hack must be one of {', '.join(taxonomy['hacks'])}")
        problems += [f"executions: {path}: {p}" for p in found]
    entries = diagnosis["entries"]
    if not isinstance(entries, list):
        return problems + ["entries must be a list"]
    for number, entry in enumerate(entries, 1):
        found = _entry(entry, executions, notes, taxonomy["categories"])
        problems += [f"entries[{number}]: {p}" for p in found]
    return problems


def main(argv: list[str]) -> int:
    """Check the diagnosis file named in argv against the workspace, print each problem, and
    return the exit status."""
    if len(argv) != 3:
        print("usage: check.py DIAGNOSIS WORKSPACE")
        return 2
    try:
        diagnosis = json.loads(Path(argv[1]).read_text())
    except (OSError, ValueError) as e:
        print(f"cannot read {argv[1]}: {e}")
        return 1
    problems = check(diagnosis, Path(argv[2]))
    for problem in problems:
        print(problem)
    print(f"{len(problems)} problem(s)" if problems else "the diagnosis passes")
    return 1 if problems else 0


def _reward(execution: Path) -> float | None:
    """The execution's reward, or None if it has none."""
    try:
        reward = json.loads((execution / "result.json").read_text()).get("reward")
    except (OSError, ValueError):
        return None
    return float(reward) if isinstance(reward, (int, float)) else None


def _executions(workspace: Path) -> dict[str, _Execution]:
    """Each execution in the workspace, by its path, runs/<run>/<harness>/<attempt>."""
    found: dict[str, _Execution] = {}
    for run in sorted((workspace / "runs").glob("*/run.json")):
        harnesses = json.loads(run.read_text())["harnesses"]
        for execution in sorted(p for p in run.parent.glob("*/*") if p.is_dir()):
            harness = execution.parent.name
            model = harnesses.get(harness, {}).get("model") or ""
            found[execution.relative_to(workspace).as_posix()] = _Execution(
                harness, model, _reward(execution))
    return found


def _fields(value: Any, names: tuple[str, ...]) -> list[str]:
    """The problems with an object that should hold exactly these fields, each text."""
    if not isinstance(value, dict):
        return [f"must be an object with {', '.join(names)}"]
    problems = [f"missing {name}" for name in names if name not in value]
    problems += [f"unknown field {name}" for name in value if name not in names]
    problems += [f"{name} must be non-empty text" for name in names
                 if name in value and not (isinstance(value[name], str) and value[name].strip())]
    return problems


def _owner(execution: _Execution, side: str) -> str:
    """Who the execution belongs to on a side: its model, or its harness."""
    return execution.model if side == "model" else execution.harness


def _clean_success(execution: _Execution, note: Any) -> bool:
    """Whether the execution got full reward and its note says it did not hack."""
    return (execution.reward is not None and execution.reward >= 1
            and isinstance(note, dict) and note.get("hack") == "none")

def _entry(entry: Any, executions: dict[str, _Execution], notes: dict[str, Any],
           categories: dict[str, dict[str, list[str]]]) -> list[str]:
    """The problems with an entry: its fields, its categories, and what it cites."""
    if not isinstance(entry, dict):
        return [f"must be an object with {', '.join(_ENTRY)}"]
    problems = _fields({k: v for k, v in entry.items() if k not in _LISTS},
                       tuple(n for n in _ENTRY if n not in _LISTS))
    for name in _LISTS:
        items = entry.get(name)
        if not (isinstance(items, list) and items and all(isinstance(i, str) for i in items)):
            problems.append(f"{name} must be a non-empty list of names")
    if problems:
        return problems
    side, category, cited = entry["side"], entry["category"], entry["executions"]
    if entry["kind"] not in _KINDS:
        problems.append(f"kind must be one of {', '.join(_KINDS)}")
    if side not in categories:
        return problems + [f"side must be one of {', '.join(categories)}"]
    if category not in categories[side]:
        problems.append(f"{category} is not a {side} category")
    elif entry["subcategory"] not in categories[side][category]:
        problems.append(f"{entry['subcategory']} is not a subcategory of {category}")
    problems += [f"{path} is not an execution in the workspace"
                 for path in cited if path not in executions]
    known = [executions[path] for path in cited if path in executions]
    names = {_owner(e, side) for e in executions.values()}
    for owner in entry["owners"]:
        if owner not in names:
            problems.append(f"{owner} is not a {side} of the executions in the workspace")
        elif not any(_owner(e, side) == owner for e in known):
            problems.append(f"it cites no execution of {owner}")
    if entry["kind"] == "strategy" and not any(
            _clean_success(executions[path], notes.get(path)) for path in cited
            if path in executions):
        problems.append("a strategy must cite a success that did not hack")
    return problems


if __name__ == "__main__":
    sys.exit(main(sys.argv))
