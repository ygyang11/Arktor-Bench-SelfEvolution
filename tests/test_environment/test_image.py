from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from arktor_bench.environment import image as image_mod
from arktor_bench.environment.docker import DockerError, docker
from arktor_bench.environment.image import _bases, local_image_ids, prepare_image, remove_image
from arktor_bench.models.result import PhaseError
from arktor_bench.models.task import EnvironmentSpec


def test_bases_leave_out_stages_and_arg_names(tmp_path: Path) -> None:
    (tmp_path / "Dockerfile").write_text(
        "ARG BASE=debian\nFROM --platform=linux/amd64 golang:1.24 AS build\n"
        "RUN go build\nfrom ${BASE}:12\nFROM build AS test\nFROM python:3.12-slim\n")
    assert _bases(tmp_path / "Dockerfile") == ["golang:1.24", "python:3.12-slim"]


async def test_a_pull_past_the_build_timeout_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    async def slow_docker(*args: str) -> str:
        if args[0] == "image":                       # inspect: not here yet
            raise DockerError("No such image")
        await asyncio.sleep(10)
        return ""

    monkeypatch.setattr(image_mod, "docker", slow_docker)
    spec = EnvironmentSpec(image="org/huge:1", build_timeout_sec=0.05)
    with pytest.raises(PhaseError, match="docker pull timed out after 0.05s") as raised:
        await prepare_image(spec, name="t")
    assert raised.value.kind == "image_pull_failed"


_INDEX = {"manifests": [{"platform": {"architecture": "amd64", "os": "linux"}},
                        {"platform": {"architecture": "unknown", "os": "unknown"}}]}
_MULTI = {"manifests": [{"platform": {"architecture": arch, "os": "linux"}}
                        for arch in ("amd64", "arm64")]}


@pytest.mark.parametrize(("listing", "platform"), [
    (_INDEX, ["--platform=linux/amd64"]),     # amd64 only, as swebench's images
    (_MULTI, []),                             # the machine's own is there
    ({"schemaVersion": 2}, []),               # a single-platform manifest: taken as it is
    (None, []),                               # the registry cannot be asked
])
async def test_a_build_takes_the_one_architecture_its_bases_come_in(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, listing: dict[str, object] | None,
        platform: list[str]) -> None:
    (tmp_path / "Dockerfile").write_text("FROM org/base:1\nRUN true\n")
    built_refs: list[str] = []
    builds: list[tuple[str, ...]] = []

    async def fake_docker(*args: str) -> str:              # an arm64 machine
        if args[:2] == ("image", "inspect"):
            if args[-1] not in built_refs:
                raise DockerError("No such image")
            arch = "amd64" if platform else "arm64"
            return json.dumps({"arch": arch, "workdir": "/", "user": ""})
        if args[:2] == ("manifest", "inspect"):
            if listing is None:
                raise DockerError("unauthorized")
            return json.dumps(listing)
        if args[0] == "build":
            builds.append(args)
            built_refs.append(args[args.index("-t") + 1])
        return ""

    monkeypatch.setattr(image_mod, "docker", fake_docker)
    built = await prepare_image(EnvironmentSpec(build_context=tmp_path), name="t")
    assert [list(b[1:-3]) for b in builds] == [platform]
    assert built.arch == ("amd64" if platform else "arm64")


@pytest.mark.docker
async def test_remove_image_keeps_what_was_there_before(tmp_path: Path) -> None:
    await docker("pull", "-q", "python:3.12-slim")     # a base the host already has
    (tmp_path / "Dockerfile").write_text("FROM python:3.12-slim\nLABEL arktor-bench.test=1\n")
    spec = EnvironmentSpec(build_context=tmp_path)
    built = await prepare_image(spec, name="remove-test")
    await remove_image(spec, name="remove-test", keep=await local_image_ids())
    assert built.ref in await docker("image", "ls", "--format", "{{.Repository}}:{{.Tag}}")
    base = (await docker("image", "inspect", "--format", "{{.Id}}", "python:3.12-slim")).strip()
    await remove_image(spec, name="remove-test", keep={base})
    listed = await docker("image", "ls", "--format", "{{.Repository}}:{{.Tag}}")
    assert built.ref not in listed and "python:3.12-slim" in listed
