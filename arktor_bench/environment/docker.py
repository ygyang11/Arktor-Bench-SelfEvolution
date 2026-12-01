"""The docker CLI, run as async subprocesses. Each command and its output go to trial.log."""

from __future__ import annotations

import asyncio
import os
import re
import shlex
import tempfile
import uuid
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress

from arktor_bench.utils.log import trace

_ERROR_TAIL = 20                       # stderr lines kept in an error message
_NAME_MAX = 128                        # an image reference is at most 255 characters
# A name docker reads back unchanged from an env file: a leading "#" would make the line a
# comment, and the name ends at the first "=".
_ENV_NAME = re.compile(r"[^#=\s][^=\s]*")


class DockerError(Exception):
    """Docker failed: a command exited non-zero, or could not run a command in the container."""


def _command_line(args: Sequence[str]) -> str:
    """The command as one line for trial.log. A multi-line argument, such as a script, becomes a
    placeholder: Bench's scripts are constants in its source."""
    return " ".join(f"<{len(arg.strip().splitlines())}-line text>" if "\n" in arg
                    else shlex.quote(arg) for arg in args)


async def spawn(args: Sequence[str], *, stdin: bool = False,
                shown: Sequence[str] | None = None) -> asyncio.subprocess.Process:
    """Start a docker command with its output piped, and record it in trial.log: as shown if
    given, else as run."""
    trace(f"$ docker {_command_line(args if shown is None else shown)}")
    try:
        return await asyncio.create_subprocess_exec(
            "docker", *args,
            stdin=asyncio.subprocess.PIPE if stdin else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
    except OSError as e:               # e.g. docker is not installed
        raise DockerError(f"cannot run docker: {e}") from e


async def kill_client(proc: asyncio.subprocess.Process) -> None:
    """Kill a docker client that is still running, and wait for it to exit."""
    if proc.returncode is None:
        with suppress(ProcessLookupError):   # it exited in the meantime
            proc.kill()
        await proc.wait()


async def _read_lines(stream: asyncio.StreamReader | None, keep: Callable[[str], None]) -> None:
    """Hand each line to keep, and to trial.log, as soon as it is complete."""
    if stream is None:
        return

    def emit(raw: bytes) -> None:
        line = raw.decode(errors="replace")
        if line.strip():
            trace(line)
        keep(line)

    rest = b""
    while chunk := await stream.read(1 << 16):
        *lines, rest = (rest + chunk).split(b"\n")
        for line in lines:
            emit(line)
    if rest:
        emit(rest)


async def docker(*args: str) -> str:
    """Run a docker command and return its stdout, or raise DockerError if it fails.

    Output reaches trial.log as it arrives, so a slow pull or build can be followed, and an
    interrupted one keeps what it printed.
    """
    proc = await spawn(args)
    stdout: list[str] = []
    stderr: deque[str] = deque(maxlen=_ERROR_TAIL)
    try:
        await asyncio.gather(_read_lines(proc.stdout, stdout.append),
                             _read_lines(proc.stderr, stderr.append))
        await proc.wait()
    finally:                           # if interrupted, don't leave the client running
        await kill_client(proc)
    if proc.returncode != 0:
        raise DockerError(f"docker {args[0]} exited {proc.returncode}: " + "\n".join(stderr))
    return "\n".join(stdout)


def safe_name(text: str) -> str:
    """The text as a valid part of an image or container name: lowercase letters and digits,
    with a dash for every run of other characters, and at most 128 characters long."""
    name = re.sub(r"[^a-z0-9]+", "-", text.lower())[:_NAME_MAX].strip("-")
    return name or "x"


def container_name(name: str) -> str:
    """A fresh container name for name: arktor-bench-<safe name>-<8 hex digits>."""
    return f"arktor-bench-{safe_name(name)}-{uuid.uuid4().hex[:8]}"


def check_env(env: Mapping[str, str]) -> None:
    """Raise ValueError for a variable an env file cannot carry unchanged. The message names the
    variable but never shows its value."""
    for key, value in env.items():
        if not _ENV_NAME.fullmatch(key):
            raise ValueError(f"invalid environment variable name {key!r}")
        if "\n" in value or "\r" in value:
            raise ValueError(f"environment variable {key} has a line break in its value")


@contextmanager
def env_file(env: Mapping[str, str]) -> Iterator[list[str]]:
    """Docker arguments that pass the variables through a temporary file, keeping their values
    out of the command line and trial.log. Raises ValueError as check_env does."""
    if not env:
        yield []
        return
    check_env(env)
    fd, name = tempfile.mkstemp(prefix="arktor-bench-env-")   # readable only by the user
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.writelines(f"{key}={value}\n" for key, value in env.items())
        yield ["--env-file", name]
    finally:
        os.unlink(name)
