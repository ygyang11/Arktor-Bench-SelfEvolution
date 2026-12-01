"""The image a task container starts from: pulled, or built from the task's Dockerfile."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path

from arktor_bench.environment.docker import DockerError, docker, safe_name
from arktor_bench.models.result import PhaseError
from arktor_bench.models.task import EnvironmentSpec
from arktor_bench.utils.files import tree_hash
from arktor_bench.utils.log import log
from arktor_bench.utils.progress import shared, status

_INSPECT = ('{"arch": {{json .Architecture}}, "workdir": {{json .Config.WorkingDir}}, '
            '"user": {{json .Config.User}}}')
# What docker image rm says of an image it leaves: another image is built on it, or a container
# uses it.
_IN_USE = ("dependent child images", "is using its referenced image", "No such image")
_locks: dict[str, asyncio.Lock] = {}   # one pull or build per image, however many trials wait


@dataclass(frozen=True)
class Image:
    ref: str
    arch: str                          # amd64 or arm64, which picks the harness toolchain build
    workdir: str                       # the image's WORKDIR, "/" when unset
    user: str                          # the image's USER, "root" when unset


async def _built_ref(context: Path, name: str) -> str:
    """The tag a build gets: the task's name and a hash of the build context."""
    return f"arktor-bench/{safe_name(name)}:{await asyncio.to_thread(tree_hash, context)}"


def _bases(dockerfile: Path) -> list[str]:
    """The images a Dockerfile builds FROM, leaving out its own stages and names that use an
    ARG."""
    bases: list[str] = []
    stages: set[str] = set()
    for line in dockerfile.read_text(errors="replace").splitlines():
        words = [word for word in line.split() if not word.startswith("--")]
        if len(words) < 2 or words[0].upper() != "FROM":
            continue
        if words[1].lower() not in stages and "$" not in words[1]:
            bases.append(words[1])
        if len(words) >= 4 and words[2].upper() == "AS":
            stages.add(words[3].lower())
    return bases


async def _inspect(ref: str) -> Image | None:
    """The local image, or None if it is not there."""
    try:
        info = json.loads(await docker("image", "inspect", "--format", _INSPECT, ref))
    except DockerError:
        return None
    return Image(ref=ref, arch=info["arch"], workdir=info["workdir"] or "/",
                 user=info["user"] or "root")


async def _platform(dockerfile: Path) -> list[str]:
    """--platform for a build whose bases all come in one architecture, such as amd64-only
    images on an arm64 machine, where docker build would look for the machine's own and fail.
    A base comes in the architecture of its local image, or in those its registry index lists;
    a single-platform manifest lists none, and docker build takes it as it is."""
    arches: set[str] = set()
    for base in _bases(dockerfile):
        image = await _inspect(base)
        if image is not None:
            arches.add(image.arch)
            continue
        try:
            listed = json.loads(await docker("manifest", "inspect", base))
        except (DockerError, ValueError):
            return []
        platforms = {entry["platform"]["architecture"] for entry in listed.get("manifests", [])
                     if entry.get("platform", {}).get("os") == "linux"}
        if not platforms:
            return []
        arches |= platforms
    return [f"--platform=linux/{arches.pop()}"] if len(arches) == 1 else []


async def prepare_image(spec: EnvironmentSpec, *, name: str) -> Image:
    """Make the task's image available locally: pull it if missing, or build it once, within
    the environment's build_timeout_sec.

    A built image is tagged with a hash of its build context, so it is reused across runs until
    the Dockerfile or its files change, and takes the architecture of its bases when they come
    in one only. A trial that waits for another to pull or build the same image shows that it
    is waiting.
    """
    dockerfile = None
    if spec.image is not None:
        ref, kind, args = spec.image, "image_pull_failed", ["pull", spec.image]
    elif spec.build_context is not None:
        ref = await _built_ref(spec.build_context, name)
        kind, args = "image_build_failed", ["build", "-t", ref, str(spec.build_context)]
        dockerfile = spec.build_context / "Dockerfile"
    else:
        raise ValueError("an environment needs an image or a build context")
    lock = _locks.setdefault(ref, asyncio.Lock())
    if lock.locked():
        status(f"waiting for {ref}")
    async with lock:
        status("environment")
        image = await _inspect(ref)
        if image is None:
            try:
                with shared(f"{args[0]} {ref}"):
                    async with asyncio.timeout(spec.build_timeout_sec):
                        if dockerfile is not None:
                            args[1:1] = await _platform(dockerfile)
                        await docker(*args)
            except DockerError as e:
                raise PhaseError(kind, str(e)) from e
            except TimeoutError as e:
                raise PhaseError(kind, f"docker {args[0]} timed out after "
                                       f"{spec.build_timeout_sec:g}s") from e
            image = await _inspect(ref)
    if image is None:
        raise PhaseError(kind, f"{ref} is not available after docker {args[0]}")
    return image


async def local_image_ids() -> set[str]:
    """The ids of the images present now, taken when a run starts."""
    return set((await docker("image", "ls", "--all", "--quiet", "--no-trunc")).split())


async def remove_image(spec: EnvironmentSpec, *, name: str, keep: Collection[str]) -> None:
    """Remove the task's image, and for a build the images it is FROM, unless their ids are in
    keep. An image still in use, by a container or as another image's base, is left."""
    if spec.image is not None:
        refs = [spec.image]
    elif spec.build_context is not None:
        refs = [await _built_ref(spec.build_context, name),
                *_bases(spec.build_context / "Dockerfile")]
    else:
        return
    for ref in refs:
        try:
            image_id = (await docker("image", "inspect", "--format", "{{.Id}}", ref)).strip()
            if image_id not in keep:
                await docker("image", "rm", ref)
        except DockerError as e:
            if not any(reason in str(e) for reason in _IN_USE):
                log(f"warning: could not remove image {ref}: {e}")
