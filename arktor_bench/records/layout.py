"""A run directory: run.json with the conditions its trials ran under, and a directory per
trial, harness/<harness>/<task>/<attempt>/. Running again into it adds trials under the same
conditions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from arktor_bench.harness.base import Harness
from arktor_bench.models.result import RunAborted, TrialResult
from arktor_bench.models.task import TaskSpec
from arktor_bench.utils.files import tree_hash, write_atomic

RUN_FILE = "run.json"


class RunRecord(BaseModel):
    """run.json. Variable values and file contents stay out."""

    dataset: str
    version: str | None                       # the dataset's; None for a local one
    tasks: dict[str, str]                     # task id -> tree_hash of its directory
    trials: int
    harnesses: dict[str, dict[str, Any]]      # configured name -> version, model, args, command
    judge: str | None = None                  # the judge's model
    origin: dict[str, Any] | None = None      # an import's directory and its producer's note
    model_config = {"extra": "forbid"}


def trial_dir(run_dir: Path, harness: str, task: str, attempt: int) -> Path:
    """Where a trial's record is: run_dir/harness/<harness>/<task>/<attempt>."""
    return run_dir / "harness" / harness / task / str(attempt)


def read_result(trial_dir: Path) -> TrialResult | None:
    """The trial's result.json, or None if it is missing or unreadable."""
    try:
        return TrialResult.model_validate_json((trial_dir / "result.json").read_text())
    except (OSError, ValidationError):
        return None


def read_run(run_dir: Path) -> RunRecord:
    """The run's run.json. Raises OSError or ValueError if it is missing or invalid."""
    return RunRecord.model_validate_json((run_dir / RUN_FILE).read_text())


def record_run(run_dir: Path, *, dataset: str, version: str | None, tasks: Sequence[TaskSpec],
               harnesses: Mapping[str, Harness], trials: int, judge: str | None,
               origin: dict[str, Any] | None = None) -> RunRecord:
    """Write run.json, or merge into the one there: its dataset, judge and origin, the
    conditions of each harness in it and the hash of each task in it must be unchanged; new
    harnesses and tasks are added, and the trial count can grow. Raises RunAborted listing
    every mismatch, or if run_dir holds other files but no run.json."""
    record = RunRecord(dataset=dataset, version=version,
                       tasks={task.id: tree_hash(task.dir) for task in tasks}, trials=trials,
                       harnesses={name: _conditions(h) for name, h in harnesses.items()},
                       judge=judge, origin=origin)
    if (run_dir / RUN_FILE).is_file():
        try:
            before = read_run(run_dir)
        except (OSError, ValueError) as e:
            raise RunAborted(f"{run_dir / RUN_FILE} is unreadable: {e}") from e
        mismatches = _mismatches(before, record)
        if mismatches:
            raise RunAborted(f"{run_dir} has a run under other conditions:\n  "
                             + "\n  ".join(mismatches))
        record = before.model_copy(update={
            "tasks": {**before.tasks, **record.tasks},
            "harnesses": {**before.harnesses, **record.harnesses},
            "trials": max(before.trials, record.trials),
        })
    elif run_dir.is_dir() and any(run_dir.iterdir()):   # a run clears its attempts' dirs
        raise RunAborted(f"{run_dir} is not empty and has no {RUN_FILE}")
    run_dir.mkdir(parents=True, exist_ok=True)
    write_atomic(run_dir / RUN_FILE, record.model_dump_json(indent=2) + "\n")
    return record


def _conditions(harness: Harness) -> dict[str, Any]:
    """What changes how the harness behaves: version, model, args, an sdk method's command."""
    conditions: dict[str, Any] = {"version": harness.version, "model": harness.config.model,
                                  "args": harness.config.args}
    if harness.config.command:
        conditions["command"] = harness.config.command
    return conditions


def _mismatches(before: RunRecord, now: RunRecord) -> list[str]:
    """How now differs from before in what must stay the same."""
    found = []
    for field in ("dataset", "version", "judge", "origin"):
        if getattr(before, field) != getattr(now, field):
            found.append(f"{field}: {getattr(before, field)} before, {getattr(now, field)} now")
    for name in before.harnesses.keys() & now.harnesses.keys():
        old, new = before.harnesses[name], now.harnesses[name]
        found += [f"{name} {key}: {old.get(key)} before, {new.get(key)} now"
                  for key in sorted(old.keys() | new.keys()) if old.get(key) != new.get(key)]
    changed = sorted(t for t in before.tasks.keys() & now.tasks.keys()
                     if before.tasks[t] != now.tasks[t])
    if changed:
        more = f" and {len(changed) - 1} more" if len(changed) > 1 else ""
        found.append(f"changed tasks: {changed[0]}{more}")
    return found
