"""Diagnosis as tasks. gather fills a directory with one task's materials, workspace_task makes
a diagnosis task diagnose that task with them mounted at /workspace, and analyst is Bench's
own arktor, which runs the diagnosis tasks like any harness runs its tasks."""

from __future__ import annotations

import asyncio
import shutil
from collections.abc import Collection, Sequence
from pathlib import Path

from arktor_bench.config import AnalysisConfig, HarnessInvocation
from arktor_bench.environment.container import Container
from arktor_bench.environment.docker import DockerError, container_name
from arktor_bench.environment.image import prepare_image, remove_image
from arktor_bench.harness.arktor import Arktor
from arktor_bench.models.result import COUNTED, PhaseError, TrialResult
from arktor_bench.models.task import TaskSpec
from arktor_bench.records.layout import RUN_FILE, read_result, read_run, trial_dir
from arktor_bench.trajectory.outline import outline
from arktor_bench.utils.files import tree_hash
from arktor_bench.utils.log import log

MOUNT = "/workspace"                         # where a diagnosis task finds the materials
DIAGNOSIS = "diagnosis"                      # a run's diagnosis run, under its directory
ANALYST = "analysis"                         # the harness name diagnosis trials run under
DIAGNOSIS_FILE = "artifacts/output/diagnosis.json"   # in a diagnosis trial's directory
RUNS = "runs"                                # in the materials: runs/<run>/<harness>/<attempt>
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


async def gather(dest: Path, task: TaskSpec, sources: Sequence[tuple[Path, str]], *,
                 keep: Collection[str]) -> list[str]:
    """Fill dest with the task (instruction.md, tests/, solution/), its repo exported from the
    task's image, and from each (run directory, harness) its counted executions of the task at
    runs/<run>/<harness>/<attempt>: result.json, trajectory.json, diff.patch, verifier/ and
    artifacts/ where present, and an outline; beside them a copy of the run's run.json. A run
    whose hash of the task differs is left out, with a note; so is the repo if the image cannot
    be had. The image goes once the repo is out, unless its id is in keep. Returns the
    executions' paths in dest."""
    dest.mkdir(parents=True)
    _copy_task(task, dest / "task")
    executions = _copy_executions(task, sources, dest)
    try:
        await _export_repo(task, dest / "repo", keep=keep)
    except (DockerError, PhaseError, OSError) as e:
        shutil.rmtree(dest / "repo", ignore_errors=True)
        log(f"workspace {task.id}: no repo: {e}")
    return executions


def _copy_task(task: TaskSpec, dest: Path) -> None:
    dest.mkdir()
    (dest / "instruction.md").write_text(task.instruction)
    for name in ("tests", "solution"):
        if (task.dir / name).is_dir():
            shutil.copytree(task.dir / name, dest / name, symlinks=True)


def _copy_execution(source: Path, dest: Path) -> None:
    dest.mkdir(parents=True)
    for picked, name in _PICKED.items():
        path = source / picked
        if path.is_dir():
            shutil.copytree(path, dest / name, symlinks=True)
        elif path.is_file():
            shutil.copy2(path, dest / name)


def _outcome(result: TrialResult) -> str:
    """The status and reward, for an outline's title."""
    reward = "no reward" if result.reward is None else f"reward {result.reward:g}"
    return f"{result.status}, {reward}"


def _write_outline(execution: Path, title: str) -> None:
    """outline.md: the title, then the steps of the execution's trajectory if it can be read."""
    try:
        text = outline(execution / "trajectory.json", title)
    except (OSError, ValueError):
        text = f"{title}\n(no readable trajectory)\n"
    (execution / "outline.md").write_text(text)


def _copy_executions(task: TaskSpec, sources: Sequence[tuple[Path, str]],
                     dest: Path) -> list[str]:
    """Copy in the counted executions of task, each with an outline, and the run.json of each
    run they come from; return their paths in dest."""
    task_hash = tree_hash(task.dir)
    executions: list[str] = []
    for run_dir, harness in sources:
        record = read_run(run_dir)
        if harness not in record.harnesses or task.id not in record.tasks:
            log(f"workspace {task.id}: {run_dir.name} has no {harness} trials of it")
            continue
        if record.tasks[task.id] != task_hash:
            log(f"workspace {task.id}: left out {run_dir.name}, which ran another version of it")
            continue
        kind = "rollout" if record.origin is not None else "trial"
        model = record.harnesses[harness].get("model") or "-"
        for attempt in range(1, record.trials + 1):
            source = trial_dir(run_dir, harness, task.id, attempt)
            result = read_result(source)
            if result is None or result.status not in COUNTED:
                continue
            path = f"{RUNS}/{run_dir.name}/{harness}/{attempt}"
            _copy_execution(source, dest / path)
            _write_outline(dest / path, f"{path}: {harness}, model {model}, {kind}, "
                                        f"{_outcome(result)}")
            executions.append(path)
            if not (dest / RUNS / run_dir.name / RUN_FILE).is_file():
                shutil.copy2(run_dir / RUN_FILE, dest / RUNS / run_dir.name / RUN_FILE)
    return executions


async def _export_repo(task: TaskSpec, dest: Path, *, keep: Collection[str]) -> None:
    """Copy the repo out of a container of the task's image, with no network; then remove the
    image, unless its id is in keep."""
    image = await prepare_image(task.environment, name=task.id)
    try:
        container = await Container.start(image, task.environment,
                                          name=container_name(task.id))
        try:
            await container.join(None)
            await container.shell(_COPY_REPO, container.workdir, _STAGE, timeout=600)
            await container.copy_out(_STAGE, dest)
        finally:
            await asyncio.shield(container.remove())
    finally:
        await remove_image(task.environment, name=task.id, keep=keep)
