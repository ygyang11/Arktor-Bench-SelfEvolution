"""One trial: start the task container, run the harness, collect, verify, write result.json."""

from __future__ import annotations

import asyncio
import tempfile
from collections.abc import Collection, Iterator, Mapping
from contextlib import AsyncExitStack, contextmanager
from datetime import UTC, datetime
from pathlib import Path

from arktor_bench.environment.container import INTERNET, Container, ExecResult
from arktor_bench.environment.docker import DockerError, container_name
from arktor_bench.environment.image import prepare_image, remove_image
from arktor_bench.environment.network import Restricted, restricted_network
from arktor_bench.harness import toolchain
from arktor_bench.harness.base import AgentContext, AgentOutput, Harness
from arktor_bench.models.result import (
    FATAL_KINDS,
    AgentPhase,
    ErrorInfo,
    Phase,
    PhaseError,
    RunAborted,
    TrialResult,
)
from arktor_bench.models.task import EnvironmentSpec, Network, TaskSpec
from arktor_bench.trial.collect import collect, git_snapshot
from arktor_bench.trial.verify import verify
from arktor_bench.utils.files import write_atomic
from arktor_bench.utils.log import trace, trial_log
from arktor_bench.utils.progress import status


def _now() -> datetime:
    return datetime.now(UTC)


class _SkipToCleanup(Exception):
    """A phase failed and is recorded: skip the rest of the trial."""


class _Phases:
    """The phases recorded so far, by name."""

    def __init__(self) -> None:
        self.done: dict[str, Phase] = {}

    @contextmanager
    def run(self, name: str) -> Iterator[None]:
        """Time the block. An exception becomes the phase's error and ends the trial early."""
        started = _now()
        trace(f"phase {name}")
        status(name)
        try:
            yield
        except RunAborted:
            raise
        except Exception as e:             # not CancelledError: a cancelled run records nothing
            if isinstance(e, PhaseError):
                error = ErrorInfo(kind=e.kind, message=str(e))
            else:                          # unclassified: the traceback goes to trial.log
                error = ErrorInfo(kind="unexpected", message=f"{type(e).__name__}: {e}")
            trace(f"phase {name} failed: {error.kind}", exc_info=True)
            self.add(name, started, error)
            raise _SkipToCleanup from e
        self.add(name, started)

    def add(self, name: str, started: datetime, error: ErrorInfo | None = None) -> None:
        self.done[name] = Phase(started_at=started, finished_at=_now(), error=error)


def _verifier_name(task: TaskSpec) -> str:
    return f"{task.id}-verifier"


async def _remove(container: Container) -> None:
    await asyncio.shield(container.remove())   # finish even if the run is being cancelled


async def _start_environment(task: TaskSpec, harness: Harness,
                             cleanup: AsyncExitStack) -> tuple[Container, str | None]:
    """The agent's container with the harness toolchain mounted, and the harness binary."""
    image = await prepare_image(task.environment, name=task.id)
    trace(f"image {image.ref} ({image.arch})")
    mounts, executable = harness.mounts(), None
    if harness.tool is not None:
        cached = await toolchain.fetch(harness.name, harness.tool, harness.version, image.arch)
        trace(f"toolchain {cached}")
        mounts[toolchain.mount_point(harness.name)] = cached
        executable = toolchain.executable(harness.name, harness.tool)
    container = await Container.start(image, task.environment, mounts=mounts,
                                      name=container_name(task.id))
    cleanup.push_async_callback(_remove, container)
    return container, executable


def _network(mode: Network, restricted: Restricted | None = None) -> str | None:
    """The network for a phase: the internet, the agent's restricted network, or none."""
    if mode == "public":
        return INTERNET
    return restricted.network if restricted is not None else None


async def _restrict(task: TaskSpec, harness: Harness, ctx: AgentContext,
                    cleanup: AsyncExitStack) -> Restricted | None:
    """The agent's restricted network, for an agent phase that allows no network: it reaches
    only the hosts the harness's model calls go to. With none, the agent gets no network."""
    if task.agent.network != "no-network":
        return None
    hosts = sorted(await harness.inference_hosts(ctx))
    trace(f"agent network: only {', '.join(hosts)}" if hosts else "agent network: none")
    if not hosts:
        return None
    restricted = await cleanup.enter_async_context(restricted_network(ctx.container.name, hosts))
    cleanup.push_async_callback(_remove, ctx.container)   # off the network before it goes
    return restricted


async def _collect(ctx: AgentContext, harness: Harness, base: str | None, trial_dir: Path,
                   archives: Path) -> tuple[ErrorInfo | None, AgentOutput | None]:
    """Collect, then parse agent/. Nothing here fails the trial: each failure is recorded as the
    collect phase's error, and a parser failure is not charged to the agent."""
    agent_dir = trial_dir / "agent"
    try:
        failures = await collect(ctx.container, ctx.task, base=base, home=ctx.home,
                                 sessions=harness.sessions, trial_dir=trial_dir,
                                 archives=archives)
    except Exception as e:                 # a bug in collect
        trace("collect failed", exc_info=True)
        failures = [f"unexpected: {e!r}"]
    parsed: AgentOutput | None = None
    try:
        parsed = harness.parse(agent_dir)
        if parsed.trajectory is not None:
            (agent_dir / "trajectory.json").write_text(
                parsed.trajectory.model_dump_json(indent=2, exclude_none=True) + "\n")
    except Exception as e:                 # a bug in the parser
        trace("parsing the agent output failed", exc_info=True)
        failures.append(f"trajectory: {e!r}")
        parsed = None
    error = ErrorInfo(kind="collect_failed", message="; ".join(failures)) if failures else None
    return error, parsed


def _agent_phase(started: datetime, finished: datetime, exec_result: ExecResult,
                 parsed: AgentOutput | None, timeout: float) -> AgentPhase:
    """Precedence: the timeout, then what the harness reported, then a non-zero exit."""
    error: ErrorInfo | None = None
    if exec_result.timed_out:
        error = ErrorInfo(kind="timeout", message=f"killed after {timeout:g}s")
    elif parsed is not None and parsed.error is not None:
        error = parsed.error
    elif exec_result.exit_code != 0:
        error = ErrorInfo(kind="exit_nonzero", message=f"exit code {exec_result.exit_code}")
    trajectory = parsed.trajectory if parsed is not None else None
    return AgentPhase(
        started_at=started, finished_at=finished, error=error, exit_code=exec_result.exit_code,
        metrics=trajectory.final_metrics if trajectory is not None else None,
    )


async def _start_verifier(task: TaskSpec, spec: EnvironmentSpec,
                          cleanup: AsyncExitStack) -> Container:
    """A fresh container from the verifier image, for separate mode."""
    image = await prepare_image(spec, name=_verifier_name(task))
    trace(f"verifier image {image.ref} ({image.arch})")
    container = await Container.start(image, spec, name=container_name(_verifier_name(task)))
    cleanup.push_async_callback(_remove, container)
    return container


async def run_trial(task: TaskSpec, harness: Harness, trial_dir: Path, *,
                    agent_timeout_sec: float, verifier_env: Mapping[str, str]) -> TrialResult:
    """Run the phases and write result.json last.

    trial_dir must not exist yet. RunAborted leaves no result.json.
    """
    trial_dir.mkdir(parents=True)
    agent_dir = trial_dir / "agent"
    agent_dir.mkdir()
    phases = _Phases()
    agent: AgentPhase | None = None
    reward: float | None = None
    with trial_log(trial_dir / "trial.log"):
        version = f" {harness.version}" if harness.version else ""
        trace(f"task {task.id}, harness {harness.name}{version}")
        async with AsyncExitStack() as cleanup:
            archives = Path(cleanup.enter_context(
                tempfile.TemporaryDirectory(prefix="arktor-bench-")))
            try:
                with phases.run("environment"):
                    container, executable = await _start_environment(task, harness, cleanup)
                with phases.run("setup"):
                    user = task.agent.user or container.user
                    ctx = AgentContext(container=container, task=task, user=user,
                                       home=await container.home(user),
                                       workdir=container.workdir, executable=executable)
                    await harness.setup(ctx)
                    command, env = harness.command(ctx), harness.env_vars(ctx)
                    base = await git_snapshot(container)
                    if base is None:
                        trace(f"no git repo at {container.workdir}: no diff")
                    restricted = await _restrict(task, harness, ctx, cleanup)
                    if restricted is not None:
                        env = {**env, **restricted.env()}
                    await container.join(_network(task.agent.network, restricted))

                trace("phase agent")
                status("agent")
                started = _now()
                try:
                    exec_result = await container.exec(
                        command.argv, stdin=command.stdin, user=user, cwd=ctx.workdir, env=env,
                        timeout=agent_timeout_sec,
                        stdout=agent_dir / "stdout.txt", stderr=agent_dir / "stderr.txt",
                    )
                except (DockerError, OSError) as e:    # Docker or Bench failed, not the agent
                    trace("phase agent failed: environment_failed", exc_info=True)
                    agent = AgentPhase(started_at=started, finished_at=_now(),
                                       error=ErrorInfo(kind="environment_failed", message=str(e)))
                    raise _SkipToCleanup from e
                finished = _now()
                if restricted is not None and (denied := await restricted.denied()):
                    trace(f"the proxy refused: {', '.join(denied)}")

                trace("phase collect")
                status("collect")
                collect_error, parsed = await _collect(ctx, harness, base, trial_dir, archives)
                phases.add("collect", finished, collect_error)
                if collect_error is not None:
                    trace(f"phase collect failed: {collect_error.message}")
                agent = _agent_phase(started, finished, exec_result, parsed, agent_timeout_sec)
                ended = f"{agent.error.kind}: {agent.error.message}" if agent.error else "ok"
                steps = agent.metrics.total_steps if agent.metrics is not None else None
                trace(f"agent {ended}, steps {steps}")
                if agent.error is not None and agent.error.kind in FATAL_KINDS:
                    raise RunAborted(f"{harness.name}: {agent.error.message}")

                with phases.run("verify"):
                    spec = task.verifier.environment
                    verifier = container
                    if spec is not None:       # separate mode: the agent's container is done
                        await container.remove()
                        verifier = await _start_verifier(task, spec, cleanup)
                    await verifier.join(_network(task.verifier.network))
                    reward = await verify(verifier, task, trial_dir, archives=archives,
                                          env=verifier_env, separate=spec is not None)
            except _SkipToCleanup:
                pass
            except RunAborted as e:
                trace(f"run aborted: {e}")
                raise
            finally:
                trace("cleanup")
        result = TrialResult(reward=reward, agent=agent, **phases.done)
        trace(f"status {result.status}, reward {result.reward}")
    write_atomic(trial_dir / "result.json", result.model_dump_json(indent=2) + "\n")
    return result


async def remove_task_images(task: TaskSpec, *, keep: Collection[str]) -> None:
    """Remove the images run_trial prepares for the task, the agent's and a separate verifier's,
    unless their ids are in keep."""
    await remove_image(task.environment, name=task.id, keep=keep)
    if task.verifier.environment is not None:
        await remove_image(task.verifier.environment, name=_verifier_name(task), keep=keep)
