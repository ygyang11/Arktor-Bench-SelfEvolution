"""Harness toolchains: fetched once into a host cache, mounted read-only into task containers.

The task image is never changed. A harness runs from /opt/arktor-bench/<name>/bin/<exe>.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import re
import shlex
import shutil
import tarfile
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from arktor_bench.config import BENCH_HOME
from arktor_bench.environment.docker import DockerError, docker
from arktor_bench.models.result import RunAborted
from arktor_bench.utils.fetch import FetchError, download
from arktor_bench.utils.log import trace
from arktor_bench.utils.progress import shared, status

CACHE = BENCH_HOME / "harnesses"
_MOUNT_ROOT = "/opt/arktor-bench"
_UV_IMAGE = "ghcr.io/astral-sh/uv:0.9.5-debian-slim"
_PYTHON = "3.12"
# wheels must load on the oldest glibc among task images: 2.28 covers Debian 10 and Ubuntu 20.04
_WHEEL_PLATFORM = {"amd64": "x86_64-manylinux_2_28", "arm64": "aarch64-manylinux_2_28"}
_locks: dict[Path, asyncio.Lock] = {}   # one fetch per toolchain, however many trials wait


@dataclass(frozen=True)
class Release:
    url: str
    sha256: str                        # from the publisher, e.g. a release manifest
    member: str | None = None          # the binary inside a .tar.gz, or None if not an archive


@dataclass(frozen=True)
class Tool(ABC):
    """How a harness's toolchain is installed. Trials run bin/<exe> from it."""

    exe: str

    @abstractmethod
    async def install(self, version: str, arch: str, dest: Path, root: str) -> None:
        """Fill dest, which trials mount at root, with this version for this architecture."""

    def key(self, version: str, arch: str) -> str:
        """Names the cached toolchain; it changes whenever what would be installed does."""
        return f"{version}-{arch}"


@dataclass(frozen=True)
class Binary(Tool):
    """One executable from the official release (claude)."""

    release: Callable[[str, str], Release]   # (version, arch) -> the download, may look it up

    async def install(self, version: str, arch: str, dest: Path, root: str) -> None:
        await asyncio.to_thread(self._download, version, arch, dest / "bin" / self.exe)

    def _download(self, version: str, arch: str, target: Path) -> None:
        release = self.release(version, arch)
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "download"
            _download_checked(release, archive)
            if release.member is None:
                shutil.move(archive, target)
            else:
                with tarfile.open(archive) as tf:
                    member = tf.extractfile(release.member)
                    if member is None:
                        raise ValueError(f"{release.member} is not a file in {release.url}")
                    with member, target.open("wb") as out:
                        shutil.copyfileobj(member, out)
        target.chmod(0o755)


@dataclass(frozen=True)
class Bundle(Tool):
    """An official release package unpacked whole: bin/<exe> and the programs it runs from
    beside it (codex)."""

    release: Callable[[str, str], Release]   # (version, arch) -> the .tar.gz, may look it up

    async def install(self, version: str, arch: str, dest: Path, root: str) -> None:
        await asyncio.to_thread(self._unpack, version, arch, dest)

    def key(self, version: str, arch: str) -> str:
        return f"{version}-{arch}-package"

    def _unpack(self, version: str, arch: str, dest: Path) -> None:
        release = self.release(version, arch)
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "download"
            _download_checked(release, archive)
            with tarfile.open(archive) as tf:
                tf.extractall(dest, filter="data")
        if not (dest / "bin" / self.exe).is_file():
            raise ValueError(f"{release.url} has no bin/{self.exe}")


@dataclass(frozen=True)
class Package(Tool):
    """A Python package installed by uv with its own interpreter (mini-swe-agent, arktor)."""

    requirement: str                   # with {version}, e.g. "mini-swe-agent=={version}"
    with_requirements: tuple[str, ...] = ()   # installed alongside, as uv tool install --with

    async def install(self, version: str, arch: str, dest: Path, root: str) -> None:
        """Install with uv in a throwaway container. dest is mounted there at root too, because
        the interpreter and venv record absolute paths."""
        env = {
            "HOME": "/tmp", "UV_CACHE_DIR": "/tmp/uv-cache", "UV_LINK_MODE": "copy",
            "UV_PYTHON_PREFERENCE": "only-managed", "UV_PYTHON_INSTALL_DIR": f"{root}/python",
            "UV_TOOL_DIR": f"{root}/tools", "UV_TOOL_BIN_DIR": f"{root}/bin",
        }
        await docker(
            "run", "--rm", "--platform", f"linux/{arch}", "--user", f"{os.getuid()}:{os.getgid()}",
            *(arg for key, value in env.items() for arg in ("-e", f"{key}={value}")),
            "-v", f"{dest}:{root}", _UV_IMAGE, "sh", "-c", self._script(version, arch),
        )

    def key(self, version: str, arch: str) -> str:
        """With a digest of the install script, which also names the Python and the packages
        installed beside."""
        digest = hashlib.sha256(self._script(version, arch).encode()).hexdigest()[:8]
        return f"{version}-{arch}-{digest}"

    def _script(self, version: str, arch: str) -> str:
        return " ".join([
            f"uv python install {_PYTHON} &&",
            f"uv tool install --python {_PYTHON} --python-platform {_WHEEL_PLATFORM[arch]}",
            shlex.quote(self.requirement.format(version=version)),
            *(f"--with {shlex.quote(requirement)}" for requirement in self.with_requirements),
        ])


def mount_point(name: str) -> str:
    return f"{_MOUNT_ROOT}/{name}"


def executable(name: str, tool: Tool) -> str:
    return f"{mount_point(name)}/bin/{tool.exe}"


def interpreter(name: str, tool: Package) -> str:
    """The Python a package runs on, to run other code that uses the package."""
    package = re.split(r"[\[<>=!~;\s]", tool.requirement, maxsplit=1)[0]
    return f"{mount_point(name)}/tools/{package}/bin/python"


async def fetch(name: str, tool: Tool, version: str | None, arch: str) -> Path:
    """The host directory holding the toolchain, fetched on first use.

    Any failure aborts the run, since every trial of this harness on this architecture would
    hit it.
    """
    if version is None:
        raise RunAborted(f"{name}: no version configured, and none built in")
    if arch not in _WHEEL_PLATFORM:   # both kinds of toolchain exist for these only
        raise RunAborted(f"{name}: no toolchain for architecture {arch}")
    dest = CACHE / f"{name}@{tool.key(version, arch)}"
    lock = _locks.setdefault(dest, asyncio.Lock())
    if lock.locked():
        status(f"waiting for {dest.name}")
    async with lock:
        status("environment")
        if dest.is_dir():
            return dest
        trace(f"toolchain {dest.name} not in cache, installing it into {dest}")
        partial = dest.with_name(dest.name + ".partial")
        try:
            shutil.rmtree(partial, ignore_errors=True)
            (partial / "bin").mkdir(parents=True)
            with shared(f"install {dest.name}"):
                await tool.install(version, arch, partial, mount_point(name))
            partial.rename(dest)
        except (FetchError, DockerError, OSError, KeyError, ValueError, tarfile.TarError) as e:
            raise RunAborted(f"{name} {version} ({arch}): toolchain fetch failed: {e}") from e
    return dest


def _download_checked(release: Release, path: Path) -> None:
    """Download the release to path, or raise ValueError if it is not what was published."""
    digest = download(release.url, path)
    if digest != release.sha256:
        raise ValueError(f"sha256 mismatch for {release.url}: "
                         f"expected {release.sha256}, got {digest}")
