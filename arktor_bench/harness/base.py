"""What a harness declares: its toolchain, how it starts, and how to read what it left behind."""

from __future__ import annotations

import json
import posixpath
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar
from urllib.parse import urlsplit

from arktor_bench.config import HarnessInvocation
from arktor_bench.environment.container import Container
from arktor_bench.environment.docker import check_env
from arktor_bench.harness.toolchain import Tool
from arktor_bench.models.result import ErrorInfo
from arktor_bench.models.task import TaskSpec
from arktor_bench.trajectory.atif import Trajectory
from arktor_bench.utils.env_vars import resolve_env_vars


@dataclass(frozen=True)
class AgentContext:
    """The agent's container as a harness sees it."""

    container: Container
    task: TaskSpec
    user: str                          # the task's agent user, or else the image's USER
    home: str
    workdir: str
    executable: str | None             # the harness binary in the container, if it has one


@dataclass(frozen=True)
class AgentCommand:
    argv: list[str]
    stdin: str | None = None           # e.g. the instruction: Linux caps one argument at 128 KiB


@dataclass(frozen=True)
class AgentOutput:
    """What the harness left behind, as parsed."""

    trajectory: Trajectory | None
    error: ErrorInfo | None = None     # the failure the harness reported, if any


def expand_home(path: str, home: str) -> str:
    """The path with a leading ~ standing for home."""
    if path == "~":
        return home
    if path.startswith("~/"):
        return posixpath.join(home, path[2:])
    return path


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """The JSON objects in a JSONL file, none if it is missing. A line that does not parse, such
    as one cut off when the agent was killed, is skipped."""
    if not path.is_file():
        return
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if isinstance(record, dict):
                yield record


def as_dict(value: Any) -> dict[str, Any]:
    """The value if it is a JSON object, or else an empty one, for reading fields a session file
    may lack."""
    return value if isinstance(value, dict) else {}


def url_host(value: Any) -> str | None:
    """The host of an http(s) URL, or None if the value is not one."""
    if not isinstance(value, str):
        return None
    try:
        url = urlsplit(value)
    except ValueError:
        return None
    return url.hostname if url.scheme in ("http", "https") and url.hostname else None


async def read_text(ctx: AgentContext, path: str) -> str:
    """A file in the agent's container, ~/ meaning the agent's home; empty if it is missing."""
    result = await ctx.container.exec(["cat", expand_home(path, ctx.home)], user=ctx.user,
                                      timeout=30)
    return result.stdout if result.exit_code == 0 else ""


class Harness(ABC):
    """A coding agent Bench can run. A subclass declares its toolchain and session paths, and
    implements command and parse."""

    name: ClassVar[str]
    tool: ClassVar[Tool | None] = None             # None: it runs what the task provides
    default_version: ClassVar[str | None] = None   # used when the config names no version
    sessions: tuple[str, ...] = ()                 # paths under $HOME copied to agent/sessions/

    def __init__(self, config: HarnessInvocation) -> None:
        self.config = config
        self._env = resolve_env_vars(config.env_vars)
        check_env(self._env)               # a bad variable stops the run before it starts

    @property
    def version(self) -> str | None:
        return self.config.version or self.default_version

    def mounts(self) -> dict[str, Path]:
        return dict(self.config.mounts)

    async def setup(self, ctx: AgentContext) -> None:
        """Copy the configured files in before the agent starts. ~/ is the agent's home, and
        the files belong to the agent user."""
        for dest, src in self.config.files.items():
            await ctx.container.copy_in(src, expand_home(dest, ctx.home), owner=ctx.user)

    def env_vars(self, ctx: AgentContext) -> dict[str, str]:
        """Variables for the agent process only, never set on the container."""
        return dict(self._env)

    async def inference_hosts(self, ctx: AgentContext) -> set[str]:
        """The hosts its model calls go to, the only ones the agent reaches where a task allows
        no network: those of the URLs in env_vars, and allowed_hosts. A harness adds its
        provider's, and those named in its config files in the container."""
        hosts = {host for value in self._env.values() if (host := url_host(value))}
        return hosts | set(self.config.allowed_hosts)

    @abstractmethod
    def command(self, ctx: AgentContext) -> AgentCommand:
        """What to run in the workdir as the agent user."""

    @abstractmethod
    def parse(self, agent_dir: Path) -> AgentOutput:
        """Read stdout.txt, stderr.txt and sessions/. Any of them may be missing after a kill."""
