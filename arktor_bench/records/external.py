"""Rollouts made elsewhere, e.g. in training, imported as a run directory.

An export has meta.json, and per rollout a directory <task>/<n>/ laid out like a trial's:
result.json with the reward and the agent phase; agent/ with what the harness left, stdout.txt
and sessions/ as Bench copies them, or a trajectory.json; and optionally agent/diff.patch and
verifier/. Anything else in it is copied as it is.
"""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from arktor_bench.config import BenchConfig, HarnessConfigs, HarnessInvocation
from arktor_bench.datasets.loader import load_dataset
from arktor_bench.harness import HARNESSES
from arktor_bench.harness.arktor_sdk import ArktorSdk
from arktor_bench.harness.base import Harness
from arktor_bench.harness.oracle import Oracle
from arktor_bench.models.result import TrialResult
from arktor_bench.models.task import TaskSpec
from arktor_bench.records.layout import read_result, record_run, trial_dir
from arktor_bench.trajectory.atif import Trajectory
from arktor_bench.utils.files import write_atomic

META_FILE = "meta.json"
_ATTEMPT = re.compile(r"[1-9][0-9]*")


class ExportMeta(BaseModel):
    dataset: str                              # a dataset Bench can load
    harness: str                              # a Bench harness, whose parser reads agent/
    model: str
    version: str                              # the harness's
    note: dict[str, Any] = Field(default_factory=dict)   # e.g. the training step
    model_config = {"extra": "forbid"}


@dataclass(frozen=True)
class _Rollout:
    task: str
    attempt: int
    dir: Path
    result: TrialResult                       # with the trajectory's metrics
    trajectory: Trajectory


def import_export(src: Path, out: Path, *, config: BenchConfig) -> None:
    """Check the whole export first and raise ValueError listing every problem; then copy it
    into out as a run directory, each trajectory parsed from agent/ by the harness's own
    parser and its metrics put in result.json, and record run.json. A rollout already in out
    is kept, so importing the export again adds only what is new."""
    meta = _meta(src)
    dataset = load_dataset(meta.dataset, config.datasets)
    harness = _harness(meta, config.harness)
    tasks = {task.id: task for task in dataset.tasks}
    rollouts: list[_Rollout] = []
    problems: list[str] = []
    for path in sorted(p for p in src.glob("*/*") if p.is_dir()):
        try:
            rollouts.append(_load(path, tasks, harness))
        except ValueError as e:
            problems.append(f"{path.relative_to(src)}: {e}")
    if problems:
        raise ValueError(f"cannot import {src}:\n  " + "\n  ".join(problems))
    if not rollouts:
        raise ValueError(f"cannot import {src}: it has no rollout directories, <task>/<n>/")
    record_run(out, dataset=dataset.name, version=dataset.version,
               tasks=[tasks[task] for task in dict.fromkeys(r.task for r in rollouts)],
               harnesses={meta.harness: harness}, trials=max(r.attempt for r in rollouts),
               judge=None, origin={"from": str(src.resolve()), "note": meta.note})
    for rollout in rollouts:
        dest = trial_dir(out, meta.harness, rollout.task, rollout.attempt)
        if read_result(dest) is None:
            _write(rollout, dest)


def _meta(src: Path) -> ExportMeta:
    try:
        return ExportMeta.model_validate_json((src / META_FILE).read_text())
    except OSError as e:
        raise ValueError(f"cannot import {src}: no {META_FILE}") from e
    except ValidationError as e:
        raise _invalid(f"{src / META_FILE}", e) from e


def _harness(meta: ExportMeta, configs: HarnessConfigs) -> Harness:
    """The harness whose parser reads the export, at the export's model and version. An
    arktor_sdk method takes its record_file from the configuration; no other needs any."""
    method = HarnessConfigs.arktor_sdk_method(meta.harness)
    if method is not None:
        configured = configs.invocation(meta.harness)
        return ArktorSdk(method, configured.model_copy(
            update={"model": meta.model, "version": meta.version, "env_vars": {}}))
    cls = HARNESSES.get(meta.harness)
    if cls is None or cls is Oracle:
        raise ValueError(f"cannot import: Bench has no parser for harness '{meta.harness}'")
    return cls(HarnessInvocation(model=meta.model, version=meta.version))


def _load(path: Path, tasks: dict[str, TaskSpec], harness: Harness) -> _Rollout:
    """A rollout, checked: its task in the dataset, its attempt a number from 1, its result.json
    valid with an agent phase, and its trajectory at hand."""
    task, attempt = path.parent.name, path.name
    if task not in tasks:
        raise ValueError(f"the dataset has no task {task}")
    if _ATTEMPT.fullmatch(attempt) is None:
        raise ValueError("the directory is not an attempt: a number from 1")
    try:
        result = TrialResult.model_validate_json((path / "result.json").read_text())
    except OSError as e:
        raise ValueError("no result.json") from e
    except ValidationError as e:
        raise _invalid("result.json", e) from e
    if result.agent is None:
        raise ValueError("result.json has no agent phase")
    trajectory = _trajectory(path / "agent", harness)
    agent = result.agent.model_copy(
        update={"metrics": trajectory.final_metrics or result.agent.metrics})
    return _Rollout(task, int(attempt), path, result.model_copy(update={"agent": agent}),
                    trajectory)


def _trajectory(agent_dir: Path, harness: Harness) -> Trajectory:
    """agent/trajectory.json if the export has one, else what the harness's parser makes of
    agent/."""
    given = agent_dir / "trajectory.json"
    if given.is_file():
        try:
            return Trajectory.model_validate_json(given.read_text())
        except ValidationError as e:
            raise _invalid("agent/trajectory.json", e) from e
    try:
        parsed = harness.parse(agent_dir)
    except Exception as e:                 # other programs' files can break a parser anyhow
        raise ValueError(f"cannot parse agent/: {e!r}") from e
    if parsed.trajectory is None:
        raise ValueError(f"no trajectory: agent/ has neither trajectory.json nor the session "
                         f"{harness.name} leaves")
    return parsed.trajectory


def _write(rollout: _Rollout, dest: Path) -> None:
    """Copy the rollout in and add its trajectory; result.json goes last, as in a trial."""
    if dest.exists():                      # left by an import that was cut off
        shutil.rmtree(dest)
    shutil.copytree(rollout.dir, dest, symlinks=True,
                    ignore=lambda folder, _: ["result.json"] if Path(folder) == rollout.dir
                    else [])
    trajectory = dest / "agent" / "trajectory.json"
    if not trajectory.is_file():
        trajectory.write_text(
            rollout.trajectory.model_dump_json(indent=2, exclude_none=True) + "\n")
    write_atomic(dest / "result.json", rollout.result.model_dump_json(indent=2) + "\n")


def _invalid(name: str, e: ValidationError) -> ValueError:
    """The first thing wrong in a file, and how many more there are."""
    first = e.errors()[0]
    location = ".".join(str(part) for part in first["loc"])
    where = f"{location}: " if location else ""
    more = f" and {e.error_count() - 1} more" if e.error_count() > 1 else ""
    return ValueError(f"invalid {name}: {where}{first['msg']}{more}")
