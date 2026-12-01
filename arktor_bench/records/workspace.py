"""Diagnosis as tasks. gather fills a directory with one task's materials, workspace_task makes
a diagnosis task diagnose that task with them mounted at /workspace, and analyst is Bench's
own arktor, which runs the diagnosis tasks like any harness runs its tasks."""

from __future__ import annotations

import asyncio
import json
import shutil
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel

from arktor_bench.config import AnalysisConfig, HarnessInvocation
from arktor_bench.environment.container import Container
from arktor_bench.environment.docker import DockerError, container_name
from arktor_bench.environment.image import prepare_image
from arktor_bench.harness.arktor import Arktor
from arktor_bench.models.result import COUNTED, PhaseError
from arktor_bench.models.task import TaskSpec
from arktor_bench.records.layout import read_result, read_run, trial_dir
from arktor_bench.utils.files import tree_hash, write_atomic
from arktor_bench.utils.log import log

MOUNT = "/workspace"                         # where a diagnosis task finds the materials
_STAGE = "/tmp/arktor-bench/repo"            # in the task's container, the repo before copy-out
# What an execution contributes, and where it goes in the materials.
_PICKED = {"result.json": "result.json", "agent/trajectory.json": "trajectory.json",
           "agent/diff.patch": "diff.patch", "verifier": "verifier", "artifacts": "artifacts"}
# Copies into $2 the files that git tracks or does not ignore in the repo holding $1, from its
# top level as each diff.patch is taken; outside a git repo, all of $1 but .git.
_COPY_REPO = """
set -e
mkdir -p "$2"
cd "$1"
if top=$(git -c safe.directory='*' rev-parse --show-toplevel 2>/dev/null); then
    cd "$top"
    git -c safe.directory='*' ls-files -z --cached --others --exclude-standard \\
        | tar --null --ignore-failed-read -T - -cf - | tar -xf - -C "$2"
else
    tar --exclude=./.git -cf - . | tar -xf - -C "$2"
fi
"""


class Execution(BaseModel):
    """A line of index.json."""

    dir: str                                 # trial1, ... from Bench runs; rollout1, ... imported
    run: str                                 # the run directory's name
    harness: str
    model: str
    status: str
    reward: float | None


def analyst(config: AnalysisConfig) -> Arktor:
    """Bench's own arktor on the configured model: the endpoint goes in as arktor's environment
    overrides, which win over any arktor.yaml, and the user's arktor.yaml, if any, is copied
    in for arktor's other settings."""
    env = {"ARKTOR_LLM_PROVIDER": config.provider, "ARKTOR_LLM_BASE_URL": config.base_url,
           "ARKTOR_LLM_API_KEY": config.api_key}
    files = {"~/.arktor/arktor.yaml": config.arktor} if config.arktor is not None else {}
    return Arktor(HarnessInvocation(model=config.model, env_vars=env, files=files))


def workspace_task(diagnosis: TaskSpec, task: TaskSpec, materials: Path) -> TaskSpec:
    """The diagnosis task made to diagnose task: task's id, and materials at /workspace."""
    environment = diagnosis.environment.model_copy(update={"mounts": {MOUNT: materials}})
    return diagnosis.model_copy(update={"id": task.id, "environment": environment})


async def gather(dest: Path, task: TaskSpec,
                 sources: Sequence[tuple[Path, str]]) -> list[Execution]:
    """Fill dest with the task (instruction.md, tests/, solution/), its repo exported from the
    task's image, and its counted executions from each (run directory, harness): result.json,
    trajectory.json, diff.patch, verifier/ and artifacts/, where present. A run whose hash of
    the task differs is left out, with a note; so is the repo if the image cannot be had.
    Writes index.json and returns its lines."""
    dest.mkdir(parents=True)
    _copy_task(task, dest / "task")
    executions = _copy_executions(task, sources, dest)
    try:
        await _export_repo(task, dest / "repo")
    except (DockerError, PhaseError, OSError) as e:
        shutil.rmtree(dest / "repo", ignore_errors=True)
        log(f"workspace {task.id}: no repo: {e}")
    write_atomic(dest / "index.json",
                 json.dumps([e.model_dump() for e in executions], indent=2) + "\n")
    return executions


def _copy_task(task: TaskSpec, dest: Path) -> None:
    dest.mkdir()
    (dest / "instruction.md").write_text(task.instruction)
    for name in ("tests", "solution"):
        if (task.dir / name).is_dir():
            shutil.copytree(task.dir / name, dest / name, symlinks=True)


def _copy_executions(task: TaskSpec, sources: Sequence[tuple[Path, str]],
                     dest: Path) -> list[Execution]:
    """The counted executions of task, numbered in the order of sources and attempts."""
    task_hash = tree_hash(task.dir)
    executions: list[Execution] = []
    numbers: Counter[str] = Counter()
    for run_dir, harness in sources:
        record = read_run(run_dir)
        if harness not in record.harnesses or task.id not in record.tasks:
            log(f"workspace {task.id}: {run_dir.name} has no {harness} trials of it")
            continue
        if record.tasks[task.id] != task_hash:
            log(f"workspace {task.id}: left out {run_dir.name}, which ran another version of it")
            continue
        kind = "rollout" if record.origin is not None else "trial"
        for attempt in range(1, record.trials + 1):
            source = trial_dir(run_dir, harness, task.id, attempt)
            result = read_result(source)
            if result is None or result.status not in COUNTED:
                continue
            numbers[kind] += 1
            name = f"{kind}{numbers[kind]}"
            _copy_execution(source, dest / name)
            executions.append(Execution(dir=name, run=run_dir.name, harness=harness,
                                        model=record.harnesses[harness]["model"],
                                        status=result.status, reward=result.reward))
    return executions


def _copy_execution(source: Path, dest: Path) -> None:
    dest.mkdir()
    for picked, name in _PICKED.items():
        path = source / picked
        if path.is_dir():
            shutil.copytree(path, dest / name, symlinks=True)
        elif path.is_file():
            shutil.copy2(path, dest / name)


async def _export_repo(task: TaskSpec, dest: Path) -> None:
    """Copy the repo out of a container of the task's image, with no network."""
    image = await prepare_image(task.environment, name=task.id)
    container = await Container.start(image, task.environment, name=container_name(task.id))
    try:
        await container.join(None)
        await container.shell(_COPY_REPO, container.workdir, _STAGE, timeout=600)
        await container.copy_out(_STAGE, dest)
    finally:
        await asyncio.shield(container.remove())
