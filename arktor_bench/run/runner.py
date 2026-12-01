"""A run: every trial of the chosen tasks and harnesses, a few at a time. Running again into the
same output directory resumes the run, keeping the trials already done."""

from __future__ import annotations

import asyncio
import shutil
import time
import traceback
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from arktor_bench.config import ModelEndpoint, RunConfig
from arktor_bench.environment.docker import DockerError, check_env, docker
from arktor_bench.environment.image import local_image_ids
from arktor_bench.harness.base import Harness
from arktor_bench.models.result import RERUN, RunAborted, TrialResult
from arktor_bench.models.task import TaskSpec
from arktor_bench.records.layout import read_result, trial_dir
from arktor_bench.trial.trial import remove_task_images, run_trial
from arktor_bench.utils.env_vars import resolve_env_vars
from arktor_bench.utils.progress import Progress, duration

DEFAULT_AGENT_TIMEOUT_SEC = 3600.0     # for a task that sets none
_RETRY_WAIT_SEC = 30.0                 # times the retry's number


@dataclass(frozen=True)
class Job:
    """One trial to run: a task, a harness under its configured name, and which attempt."""

    task: TaskSpec
    name: str                          # the harness as configured, e.g. arktor_sdk.comagent
    harness: Harness
    attempt: int                       # 1 to trials
    dir: Path                          # out/harness/<name>/<task>/<attempt>

    @property
    def label(self) -> str:
        return f"{self.name} {self.task.id} #{self.attempt}"


Results = list[tuple[Job, TrialResult]]


def judge_env(judge: ModelEndpoint | None) -> dict[str, str]:
    """What rewardkit's LLM judges read. "openai/" only picks LiteLLM's OpenAI-compatible client;
    the model name reaches base_url as written."""
    if judge is None:
        return {}
    return {"REWARDKIT_JUDGE": f"openai/{judge.model}", "OPENAI_BASE_URL": judge.base_url,
            "OPENAI_API_KEY": judge.api_key}


async def run(tasks: Sequence[TaskSpec], harnesses: Mapping[str, Harness], *, trials: int,
              out: Path, config: RunConfig) -> Results:
    """Run every trial not done yet in out, after checking for what would fail them all. A
    trial's RunAborted stops the run: the running trials are cancelled, and it propagates."""
    jobs, done = plan(tasks, harnesses, trials, out)
    if not jobs:
        return done
    await preflight(jobs)
    with Progress(len(jobs) + len(done), done=len(done)) as progress:
        ran = await execute(jobs, concurrency=config.concurrency, retries=config.retries,
                            verifier_env=judge_env(config.judge),
                            remove_images=config.remove_images, progress=progress)
    return done + ran


def plan(tasks: Sequence[TaskSpec], harnesses: Mapping[str, Harness], trials: int,
         out: Path) -> tuple[list[Job], Results]:
    """The jobs to run, in order, and those already done. Each attempt covers every task before
    the next one starts, and a task's harnesses run side by side, sharing its image. A job is
    done when its result.json holds a status outside RERUN."""
    jobs: list[Job] = []
    done: Results = []
    for attempt in range(1, trials + 1):
        for task in tasks:
            for name, harness in harnesses.items():
                job = Job(task, name, harness, attempt, trial_dir(out, name, task.id, attempt))
                result = read_result(job.dir)
                if result is not None and result.status not in RERUN:
                    done.append((job, result))
                else:
                    jobs.append(job)
    return jobs, done


async def preflight(jobs: Sequence[Job]) -> None:
    """Raise RunAborted listing every problem that would fail all trials of a harness or a task:
    a host path that does not exist, a ${VAR} that is not set, a variable an env file cannot
    carry, or Docker not answering. A harness's own variables are checked when it is made."""
    problems: list[str] = []
    for name, harness in {job.name: job.harness for job in jobs}.items():
        for dest, src in [*harness.config.files.items(), *harness.config.mounts.items()]:
            if not src.exists():
                problems.append(f"{name}: {src}, for {dest}, does not exist")
    tasks_by_problem: dict[str, list[str]] = defaultdict(list)
    for task in {job.task.id: job.task for job in jobs}.values():
        environments = [task.environment, task.verifier.environment]
        for env in [*(e.env_vars for e in environments if e is not None),
                    task.verifier.env_vars]:
            try:
                check_env(resolve_env_vars(env))
            except ValueError as e:
                tasks_by_problem[str(e)].append(task.id)
    for problem, ids in tasks_by_problem.items():
        more = f" and {len(ids) - 1} more" if len(ids) > 1 else ""
        problems.append(f"{ids[0]}{more}: {problem}")
    try:
        await docker("version", "--format", "{{.Server.Version}}")
    except DockerError as e:
        problems.append(f"docker: {e}")
    if problems:
        raise RunAborted("the run cannot start:\n  " + "\n  ".join(problems))


async def execute(jobs: Sequence[Job], *, concurrency: int, retries: int,
                  verifier_env: Mapping[str, str], remove_images: bool,
                  progress: Progress) -> Results:
    """Run the jobs, at most concurrency at a time, starting them in order. With remove_images,
    a task's images go after its last job, unless they were present before."""
    slots = asyncio.Semaphore(concurrency)
    keep = await local_image_ids() if remove_images else set()
    left = Counter(job.task.id for job in jobs)
    results: Results = []

    async def one(job: Job) -> None:
        result = await _run_job(job, slots=slots, retries=retries, verifier_env=verifier_env,
                                progress=progress)
        if result is not None:
            results.append((job, result))
        left[job.task.id] -= 1
        if remove_images and left[job.task.id] == 0:
            await remove_task_images(job.task, keep=keep)

    try:
        async with asyncio.TaskGroup() as group:
            for job in jobs:
                group.create_task(one(job))
    except* RunAborted as aborted:
        raise aborted.exceptions[0] from None
    return results


async def _run_job(job: Job, *, slots: asyncio.Semaphore, retries: int,
                   verifier_env: Mapping[str, str], progress: Progress) -> TrialResult | None:
    """Run the job's trial; while it ends in a RERUN status and retries are left, wait and run
    it again. None if it crashed."""
    started = time.monotonic()
    result = await _try(job, slots=slots, verifier_env=verifier_env, progress=progress)
    for retry in range(1, retries + 1):
        if result is None or result.status not in RERUN:
            break
        wait = _RETRY_WAIT_SEC * retry
        progress.note(f"{job.label}: {result.status}, retry {retry}/{retries} in {wait:g}s")
        await asyncio.sleep(wait)
        result = await _try(job, slots=slots, verifier_env=verifier_env, progress=progress)
    ended = (f"{result.status}, reward {result.reward}" if result is not None
             else "crashed, to be rerun on resume")
    progress.finished(f"{job.label}: {ended} ({duration(time.monotonic() - started)})")
    return result


async def _try(job: Job, *, slots: asyncio.Semaphore, verifier_env: Mapping[str, str],
               progress: Progress) -> TrialResult | None:
    """Run the job's trial once, in an empty directory, holding a slot. A crash is a bug: its
    traceback is shown and None returned, leaving no result.json."""
    async with slots:
        if job.dir.exists():               # left by an earlier try, or an earlier run
            await asyncio.to_thread(shutil.rmtree, job.dir)
        with progress.trial(job.label):
            try:
                return await run_trial(
                    job.task, job.harness, job.dir, verifier_env=verifier_env,
                    agent_timeout_sec=job.task.agent.timeout_sec or DEFAULT_AGENT_TIMEOUT_SEC)
            except RunAborted:
                raise
            except Exception:
                progress.note(f"{job.label}: crashed\n{traceback.format_exc().rstrip()}")
                return None

