"""A running task container: start it, run commands in it, copy files in and out, remove it."""

from __future__ import annotations

import asyncio
import csv
import io
import shlex
import tarfile
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import BinaryIO

from arktor_bench.environment.docker import DockerError, docker, env_file, kill_client, spawn
from arktor_bench.environment.image import Image
from arktor_bench.models.result import PhaseError
from arktor_bench.models.task import EnvironmentSpec
from arktor_bench.utils.env_vars import resolve_env_vars
from arktor_bench.utils.log import log, trace

# docker exec makes the started process the leader of its own process group. The wrapper prints
# the group id to stderr first, so a timeout can signal the whole group inside the container.
# Killing only the docker client would leave the process running. Without that line the wrapper
# never ran: docker itself failed, and its exit code is not the command's.
_MARKER = b"__arktor_bench_pgid__="
_WRAPPER = f'echo {_MARKER.decode()}$$ >&2; exec "$@"'
_KILL_GRACE_S = 10.0
INTERNET = "bridge"                    # Docker's default network, which reaches the internet

# Creates directory $1, and gives the directories it had to create to user $2.
_MAKE_DIRS = """
set -e
top=; dir=$1
while [ ! -e "$dir" ]; do top=$dir; dir=$(dirname "$dir"); done
mkdir -p "$1"
if [ -n "$top" ]; then chown -R "$2" "$top"; fi
"""
# Prints dir or file for $1, following a link, or nothing if it does not exist.
_PATH_KIND = 'if [ -d "$1" ]; then echo dir; elif [ -e "$1" ]; then echo file; fi'


@dataclass(frozen=True)
class ExecResult:
    exit_code: int | None              # None if killed at the timeout
    stdout: str = ""                   # empty when written to a file
    stderr: str = ""

    @property
    def timed_out(self) -> bool:
        return self.exit_code is None

    @property
    def status(self) -> str:
        """How the command ended, as "exited 1" or "timed out"."""
        return "timed out" if self.timed_out else f"exited {self.exit_code}"

    def check(self, what: str) -> None:
        """Raise DockerError naming what ran, unless it exited 0. The message ends with the tail
        of its stderr."""
        if self.exit_code != 0:
            raise DockerError(f"{what} {self.status}: {self.stderr.strip()[-2000:]}")


def _bind_mount(src: Path, dest: str) -> str:
    """A read-only --mount value. Its fields are CSV, so a comma in a path gets quoted."""
    out = io.StringIO()
    csv.writer(out, lineterminator="").writerow(
        ["type=bind", f"source={src}", f"target={dest}", "readonly"])
    return out.getvalue()


def _output(path: Path | None) -> BinaryIO:
    """The file a stream is written to, or an in-memory buffer when there is none."""
    return open(path, "wb") if path is not None else io.BytesIO()  # noqa: SIM115


def _text(sink: BinaryIO) -> str:
    return sink.getvalue().decode(errors="replace") if isinstance(sink, io.BytesIO) else ""


async def _copy(stream: asyncio.StreamReader | None, sink: BinaryIO) -> None:
    if stream is None:
        return
    while chunk := await stream.read(1 << 16):
        sink.write(chunk)


class _Stderr:
    """Copies a command's stderr to its sink, taking off the wrapper's first line."""

    def __init__(self, sink: BinaryIO) -> None:
        self.sink = sink
        self.pgid: int | None = None   # set once the wrapper has run
        self.error = ""                # docker's own message when it has not

    async def copy(self, stream: asyncio.StreamReader | None) -> None:
        if stream is None:
            return
        first = await stream.readline()
        if first.startswith(_MARKER):
            self.pgid = int(first[len(_MARKER):])
        else:
            self.error = first.decode(errors="replace").strip()
            self.sink.write(first)
        await _copy(stream, self.sink)


async def _finish(proc: asyncio.subprocess.Process, stdin: str | None) -> None:
    """Write stdin, if any, then wait for the process to exit."""
    if stdin is not None and proc.stdin is not None:
        try:
            proc.stdin.write(stdin.encode())
            await proc.stdin.drain()
            proc.stdin.close()
        except (BrokenPipeError, ConnectionResetError):
            trace("the process exited before reading all of stdin")
    await proc.wait()


def _skip_unsafe(member: tarfile.TarInfo, dest: str) -> tarfile.TarInfo | None:
    """The data extraction filter, except that a member it refuses, such as a link pointing
    outside the copy, is skipped rather than failing the whole copy."""
    try:
        return tarfile.data_filter(member, dest)
    except tarfile.FilterError as e:
        trace(f"skipped: {e}")
        return None


class Container:
    def __init__(self, name: str, workdir: str, user: str) -> None:
        self.name = name
        self.workdir = workdir         # the task's workdir, or the image's WORKDIR
        self.user = user               # the image's USER, who runs a command given no user
        self.network: str | None = INTERNET   # the one it is on, docker run's default at first
        self._removed = False

    @classmethod
    async def start(cls, image: Image, spec: EnvironmentSpec, *, name: str,
                    mounts: Mapping[str, Path] | None = None) -> Container:
        """Run the image's entrypoint with a command that keeps the container alive.

        Mounts, the spec's and the given ones, are read-only, and a missing source is an error
        rather than an empty directory. If starting fails or is cancelled, nothing is left behind.
        """
        args = ["run", "--detach", "--name", name, "--label", "arktor-bench=1"]
        if spec.workdir:
            args += ["--workdir", spec.workdir]
        if spec.cpus:
            args += ["--cpus", str(spec.cpus)]
        if spec.memory_mb:
            args += ["--memory", f"{spec.memory_mb}m"]
        if spec.gpus:
            args += ["--gpus", str(spec.gpus)]
        for dest, src in {**(mounts or {}), **spec.mounts}.items():
            args += ["--mount", _bind_mount(src, dest)]
        container = cls(name, spec.workdir or image.workdir, image.user)
        started = False
        try:
            with env_file(resolve_env_vars(spec.env_vars)) as env_args:
                await docker(*args, *env_args, image.ref, "sh", "-c", "sleep infinity")
            started = True
        except (DockerError, ValueError) as e:
            raise PhaseError("container_start_failed", str(e)) from e
        finally:
            if not started:            # docker run may have created it before failing
                await asyncio.shield(container.remove())
        return container

    async def exec(self, argv: Sequence[str], *, user: str | None = None, cwd: str | None = None,
                   env: Mapping[str, str] | None = None, stdin: str | None = None,
                   timeout: float | None = None, stdout: Path | None = None,
                   stderr: Path | None = None) -> ExecResult:
        """Run a command and wait for it.

        On timeout, its whole process group gets TERM, then KILL after a grace period. A user of
        None means the image's USER. Output goes to the given files, or is returned otherwise.
        Raises DockerError if docker could not run the command, or the container stopped under it.
        """
        args = ["exec"] + (["--interactive"] if stdin is not None else [])
        args += ["--user", user] if user is not None else []
        args += ["--workdir", cwd] if cwd is not None else []
        with env_file(env or {}) as env_args, _output(stdout) as out, _output(stderr) as err:
            options = [*args, *env_args, self.name]
            proc = await spawn([*options, "sh", "-c", _WRAPPER, "sh", *argv],
                               stdin=stdin is not None, shown=[*options, *argv])
            wrapper = _Stderr(err)
            # Tasks, not a gather: a gather cancelled unawaited leaves an error never retrieved.
            pumps = [asyncio.create_task(_copy(proc.stdout, out)),
                     asyncio.create_task(wrapper.copy(proc.stderr))]
            timed_out = False
            try:
                try:
                    await asyncio.wait_for(_finish(proc, stdin), timeout)
                except TimeoutError:
                    timed_out = True
                    trace(f"timeout after {timeout}s, stopping {shlex.join(argv)[:200]}")
                    await self._stop(proc, wrapper.pgid)
                await asyncio.gather(*pumps)
            finally:                   # if interrupted: stop the client, the trial removes the rest
                for pump in pumps:
                    pump.cancel()
                await kill_client(proc)
            result = ExecResult(None if timed_out else proc.returncode, _text(out), _text(err))
        trace(result.status)
        if wrapper.pgid is None:
            raise DockerError(f"docker exec failed: {wrapper.error or 'no output'}")
        if result.exit_code not in (0, None) and not await self._running():
            raise DockerError("the container stopped while the command was running")
        return result

    async def shell(self, script: str, *args: str, user: str = "root",
                    timeout: float = 120) -> str:
        """Run a script for one of Bench's own steps, with args as $1, $2 and so on.

        It runs as root unless a user is given. Unlike exec, a non-zero exit is an error: it
        raises DockerError. Returns the stdout.
        """
        result = await self.exec(["sh", "-c", script, "sh", *args], user=user, timeout=timeout)
        result.check("helper script")
        return result.stdout

    async def home(self, user: str) -> str:
        """The user's home directory, or / when it is unset."""
        return (await self.shell('printf %s "$HOME"', user=user)) or "/"

    async def copy_in(self, src: Path, dest: str, *, owner: str) -> None:
        """Copy a host file, or a directory's contents, into the container.

        Afterwards dest and everything under it belong to owner, what was there before included,
        and so do the directories created to hold it.
        """
        is_dir = src.is_dir()
        await self.shell(_MAKE_DIRS, dest if is_dir else str(PurePosixPath(dest).parent), owner)
        await docker("cp", f"{src}/." if is_dir else str(src), f"{self.name}:{dest}")
        # docker cp leaves the copy owned by root or by the host user's uid
        await self.shell('chown -R "$1" "$2"', owner, dest)

    async def copy_out(self, src: str, dest: Path, *, exclude: Sequence[str] = (),
                       archive: Path | None = None) -> None:
        """Copy a file, or a directory's contents, out of the container.

        Raises FileNotFoundError if the source is missing, and follows it if it is a link. A
        directory is packed by tar in the container, so it needs tar there, and exclude patterns
        follow tar --exclude. Links in it that point outside the copy are skipped; the tar, kept
        at archive if one is given, still has them.
        """
        kind = (await self.shell(_PATH_KIND, src)).strip()
        if not kind:
            raise FileNotFoundError(src)
        if kind == "file":
            dest.parent.mkdir(parents=True, exist_ok=True)
            await docker("cp", "--follow-link", f"{self.name}:{src}", str(dest))
            return
        # Not docker cp, which brings links pointing outside the copy out as they are, so they
        # point at the host's own files, and fails halfway on one that climbs far enough out.
        dest.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            tar = archive or Path(tmp) / "copy.tar"
            result = await self.exec(["tar", "-C", src, "-cf", "-",
                                      *(f"--exclude={pattern}" for pattern in exclude), "."],
                                     user="root", timeout=600, stdout=tar)
            result.check(f"tar {src}")
            with tarfile.open(tar) as tf:
                tf.extractall(dest, filter=_skip_unsafe)

    async def unpack(self, archive: Path, dest: str, *, owner: str) -> None:
        """Unpack a tar kept by copy_out into directory dest, links and all, so dest matches the
        source exactly. Needs tar in the container. Owners are set as copy_in sets them."""
        inside = "/tmp/arktor-bench-unpack.tar"
        await self.shell(_MAKE_DIRS, dest, owner)
        await docker("cp", str(archive), f"{self.name}:{inside}")
        await self.shell('tar -xf "$1" -C "$2" && rm -f "$1" && chown -R "$3" "$2"',
                         inside, dest, owner)

    async def join(self, network: str | None) -> None:
        """Leave its network and join this one; None leaves it with loopback only. Joining the
        network it is on does nothing. Raises PhaseError if docker fails."""
        if network == self.network:
            return
        try:
            if self.network is not None:
                await docker("network", "disconnect", self.network, self.name)
                self.network = None
            if network is not None:
                await docker("network", "connect", network, self.name)
                self.network = network
        except DockerError as e:
            raise PhaseError("network_failed", str(e)) from e

    async def remove(self) -> None:
        """Force-remove the container. Safe to call more than once."""
        if self._removed:
            return
        self._removed = True
        try:
            await docker("rm", "--force", self.name)
        except DockerError as e:
            log(f"warning: could not remove container {self.name}: {e}")

    async def _stop(self, proc: asyncio.subprocess.Process, pgid: int | None) -> None:
        """TERM the process group, KILL it after a grace period, then let the client go."""
        for signal in ("TERM", "KILL"):
            if pgid is not None:
                try:
                    await self.shell('kill -s "$1" -- "-$2" 2>/dev/null || true',
                                     signal, str(pgid), timeout=30)
                except DockerError as e:
                    trace(f"kill -s {signal} failed: {e}")
            try:
                await asyncio.wait_for(proc.wait(), _KILL_GRACE_S)
                return
            except TimeoutError:
                pass
        trace("still running after KILL, detaching the docker client")
        await kill_client(proc)

    async def _running(self) -> bool:
        try:
            state = await docker("container", "inspect", "--format", "{{.State.Running}}",
                                 self.name)
        except DockerError:
            return False
        return state.strip() == "true"
