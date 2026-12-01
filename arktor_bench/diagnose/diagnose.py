"""diagnose: chosen tasks of one or more runs, each diagnosed by Bench's own arktor in a
container, as a run of diagnosis tasks in the first run's diagnosis/."""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import get_args

from arktor_bench.config import BenchConfig, RunConfig
from arktor_bench.datasets.loader import Dataset, load_dataset
from arktor_bench.datasets.task_dir import load_task
from arktor_bench.environment.docker import DockerError
from arktor_bench.environment.image import local_image_ids
from arktor_bench.models.diagnosis import CATEGORIES, Hack
from arktor_bench.models.result import COUNTED, RunAborted
from arktor_bench.models.task import TaskSpec
from arktor_bench.records.layout import RunRecord, read_result, read_run, record_run, trial_dir
from arktor_bench.records.workspace import ANALYST, DIAGNOSIS, analyst, gather, workspace_task
from arktor_bench.run.runner import run
from arktor_bench.utils.files import tree_hash
from arktor_bench.utils.progress import Progress

TASK_DIR = Path(__file__).parent / "task"     # the diagnosis task
_CHECK = TASK_DIR / "tests" / "check.py"      # also put in the materials, for the analyst
_TAXONOMY = "taxonomy.json"                   # beside it: the categories and hacks it accepts


class NothingToDiagnose(ValueError):
    """No task was named, and none in the runs fell short of full reward."""


async def diagnose(run_dirs: Sequence[Path], *, harnesses: Sequence[str] = (),
                   tasks: Sequence[str] = (), include_passed: bool = False,
                   config: BenchConfig) -> Path:
    """Diagnose the chosen tasks into run_dirs[0]/diagnosis, keeping the diagnoses already
    there that passed the check and making the others anew, and return that directory. A task
    is chosen when it is named, or else when one of its counted executions in the runs fell
    short of full reward, or with include_passed, when it has any. Raises ValueError listing
    every problem with the inputs, and RunAborted as a run does, or when the diagnosis there
    drew on other runs, harnesses or trial counts; NothingToDiagnose, a ValueError, when no
    task is chosen."""
    run_dirs = [run_dir.resolve() for run_dir in run_dirs]   # a real name for each, even "."
    records = _records(run_dirs)
    sources = _sources(records, harnesses)
    first = records[run_dirs[0]]
    chosen = _chosen(records, sources, load_dataset(first.dataset, config.datasets), tasks,
                     include_passed)
    analysis = config.require_analysis()
    harness = analyst(analysis)
    out = run_dirs[0] / DIAGNOSIS
    diagnosis = load_task(TASK_DIR)
    with tempfile.TemporaryDirectory(prefix="arktor-bench-diagnose-") as tmp:
        root = Path(tmp)
        specs = [workspace_task(diagnosis, task, root / task.id) for task in chosen]
        record_run(out, dataset=first.dataset, version=first.version, tasks=specs,
                   harnesses={ANALYST: harness}, trials=1, judge=None,
                   origin={"runs": {str(run_dir): {"harnesses": [h for d, h in sources
                                                                 if d == run_dir],
                                                   "trials": records[run_dir].trials}
                                    for run_dir in run_dirs}})
        todo = [task for task in chosen
                if (result := read_result(trial_dir(out, ANALYST, task.id, 1))) is None
                or result.reward != 1]
        for task in todo:              # a diagnosis that did not pass the check is made anew
            shutil.rmtree(trial_dir(out, ANALYST, task.id, 1), ignore_errors=True)
        await _prepare(todo, sources, root, concurrency=analysis.concurrency)
        await run(specs, {ANALYST: harness}, trials=1, out=out,
                  config=RunConfig(concurrency=analysis.concurrency))
    return out


def _records(run_dirs: Sequence[Path]) -> dict[Path, RunRecord]:
    """Each run's run.json. Raises ValueError listing every run without one, of another dataset
    or version than the first, or with a directory name another has."""
    problems: list[str] = []
    records: dict[Path, RunRecord] = {}
    for run_dir in run_dirs:
        try:
            records[run_dir] = read_run(run_dir)
        except (OSError, ValueError):
            problems.append(f"{run_dir} is not a run directory: it has no readable run.json")
    names = [run_dir.name for run_dir in run_dirs]
    shared = sorted({name for name in names if names.count(name) > 1})
    if shared:
        problems.append(f"run directories must have different names: {', '.join(shared)}")
    first = next(iter(records.values()), None)
    for run_dir, record in records.items():
        if first is not None and (record.dataset, record.version) != (first.dataset,
                                                                      first.version):
            problems.append(f"{run_dir} ran {_dataset(record)}, not {_dataset(first)} "
                            "as the first did")
    if problems:
        raise ValueError("cannot diagnose:\n  " + "\n  ".join(problems))
    return records


def _dataset(record: RunRecord) -> str:
    return f"{record.dataset}@{record.version}" if record.version else record.dataset


def _sources(records: Mapping[Path, RunRecord],
             harnesses: Sequence[str]) -> list[tuple[Path, str]]:
    """Every (run, harness) pair, or those of the named harnesses. Raises ValueError for a name
    in none of the runs."""
    known = {name for record in records.values() for name in record.harnesses}
    unknown = sorted(set(harnesses) - known)
    if unknown:
        raise ValueError(f"no run has the harness {', '.join(unknown)}; "
                         f"they have {', '.join(sorted(known))}")
    return [(run_dir, name) for run_dir, record in records.items() for name in record.harnesses
            if not harnesses or name in harnesses]


def _chosen(records: Mapping[Path, RunRecord], sources: Sequence[tuple[Path, str]],
            dataset: Dataset, tasks: Sequence[str], include_passed: bool) -> list[TaskSpec]:
    """Among the dataset's tasks with a counted execution of their current version in the
    sources: the named ones, else those with one below full reward, or all with
    include_passed. Raises ValueError for a task named twice or without such an execution, or
    if none is chosen."""
    by_id = {task.id: task for task in dataset.tasks}
    hashes: dict[str, str] = {}
    rewards: dict[str, list[float]] = {}          # task -> its counted executions' rewards
    for run_dir, harness in sources:
        record = records[run_dir]
        for task_id, task_hash in record.tasks.items():
            if task_id not in by_id:
                continue
            if task_id not in hashes:
                hashes[task_id] = tree_hash(by_id[task_id].dir)
            if hashes[task_id] != task_hash:
                continue
            for attempt in range(1, record.trials + 1):
                result = read_result(trial_dir(run_dir, harness, task_id, attempt))
                if result is not None and result.status in COUNTED:
                    rewards.setdefault(task_id, []).append(result.reward or 0.0)
    if tasks:
        repeated = sorted({task_id for task_id in tasks if tasks.count(task_id) > 1})
        if repeated:
            raise ValueError(f"tasks named more than once: {', '.join(repeated)}")
        missing = [task_id for task_id in tasks if task_id not in rewards]
        if missing:
            raise ValueError(f"no counted execution of the current version of "
                             f"{', '.join(missing)} in the runs")
        return [by_id[task_id] for task_id in tasks]
    chosen = [by_id[task_id] for task_id in sorted(rewards)
              if include_passed or min(rewards[task_id]) < 1]
    if not chosen:
        raise NothingToDiagnose("no task to diagnose: no counted execution of the current "
                                "version of a task fell short of full reward")
    return chosen


def _taxonomy() -> str:
    """What check.py checks entries and notes against: each side's categories, and the hacks."""
    return json.dumps({"categories": CATEGORIES, "hacks": list(get_args(Hack))}, indent=2) + "\n"


async def _prepare(tasks: Sequence[TaskSpec], sources: Sequence[tuple[Path, str]],
                   root: Path, *, concurrency: int) -> None:
    """Gather each task's materials into root/<task>, a few at a time in a Progress, with
    check.py and the categories it checks against. Raises RunAborted if Docker does not
    answer."""
    if not tasks:
        return
    try:
        keep = await local_image_ids()
    except DockerError as e:
        raise RunAborted(f"docker: {e}") from e
    taxonomy = _taxonomy()
    slots = asyncio.Semaphore(concurrency)

    async def one(task: TaskSpec, progress: Progress) -> None:
        async with slots:
            with progress.trial(f"workspace {task.id}"):
                executions = await gather(root / task.id, task, sources, keep=keep)
                shutil.copy2(_CHECK, root / task.id / "check.py")
                (root / task.id / _TAXONOMY).write_text(taxonomy)
            progress.finished(f"workspace {task.id}: {len(executions)} executions")

    with Progress(len(tasks)) as progress:
        async with asyncio.TaskGroup() as group:
            for task in tasks:
                group.create_task(one(task, progress))
