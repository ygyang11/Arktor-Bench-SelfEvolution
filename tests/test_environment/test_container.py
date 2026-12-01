from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from arktor_bench.environment.container import INTERNET, Container
from arktor_bench.environment.docker import DockerError, docker, safe_name
from arktor_bench.environment.image import prepare_image
from arktor_bench.models.result import PhaseError
from arktor_bench.models.task import EnvironmentSpec

FIXTURE = Path(__file__).parents[1] / "fixtures" / "packs" / "general" / "T001_min"
SPEC = EnvironmentSpec(build_context=FIXTURE / "environment")
pytestmark = pytest.mark.docker


@pytest.fixture
async def container(request: pytest.FixtureRequest) -> AsyncIterator[Container]:
    started = await Container.start(await prepare_image(SPEC, name="t"), SPEC,
                                    name=f"arktor-bench-{safe_name(request.node.name)}")
    yield started
    await started.remove()


async def test_timeout_kills_the_process_group(container: Container) -> None:
    result = await container.exec(["sh", "-c", "sleep 300 & sleep 301"], timeout=1)
    assert result.timed_out
    count = ("import os; print(sum(open(f'/proc/{p}/cmdline', 'rb').read().startswith("
             "b'sleep\\x0030') for p in os.listdir('/proc') if p.isdigit()))")   # not PID 1
    assert (await container.shell(f'python3 -c "{count}"')).strip() == "0"


async def test_exec_raises_when_docker_fails(container: Container) -> None:
    with pytest.raises(DockerError, match="unable to find user"):
        await container.exec(["true"], user="no-such-user")

    async def stop_soon() -> None:
        await asyncio.sleep(1)
        await docker("stop", "--time", "1", container.name)

    stopping = asyncio.create_task(stop_soon())
    with pytest.raises(DockerError, match="container stopped"):
        await container.exec(["sleep", "30"])
    await stopping


async def test_copy_in_gives_created_dirs_to_the_owner(container: Container,
                                                       tmp_path: Path) -> None:
    (tmp_path / "auth.json").write_text("{}")
    await container.copy_in(tmp_path / "auth.json", "/tmp/home/.tool/auth.json", owner="nobody")
    owners = await container.shell("stat -c %U /tmp /tmp/home /tmp/home/.tool "
                                   "/tmp/home/.tool/auth.json")
    assert owners.split() == ["root", "nobody", "nobody", "nobody"]


async def test_copy_out_honors_exclude_and_skips_links_out(container: Container,
                                                           tmp_path: Path) -> None:
    await container.shell("mkdir -p /out/keep/__pycache__ && touch /out/a.py /out/a.pyc "
                          "/out/keep/b.py /out/keep/__pycache__/c && ln -s b.py /out/keep/rel "
                          "&& ln -s /etc/passwd /out/keep/abs")
    await container.copy_out("/out", tmp_path / "out", exclude=["*.pyc", "__pycache__"])
    copied = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*")
                    if not p.is_dir())
    assert copied == ["out/a.py", "out/keep/b.py", "out/keep/rel"]


async def test_copy_out_leaves_no_link_out_of_the_copy(container: Container,
                                                       tmp_path: Path) -> None:
    await container.shell("mkdir -p /out/sub && echo data > /out/a.txt && ln -s a.txt /out/rel "
                          "&& ln -s /etc/passwd /out/sub/abs && ln -s ../../../../x /out/sub/up "
                          "&& ln -s /out/a.txt /link")
    await container.copy_out("/out", tmp_path / "out")
    await container.copy_out("/link", tmp_path / "file")
    links = {p.relative_to(tmp_path).as_posix(): os.readlink(p) for p in tmp_path.rglob("*")
             if p.is_symlink()}
    assert links == {"out/rel": "a.txt"}
    assert (tmp_path / "file").read_text() == "data\n"


async def test_start_rejects_a_missing_mount_source(tmp_path: Path) -> None:
    name = "arktor-bench-test-missing-mount"
    with pytest.raises(PhaseError, match="does not exist") as error:
        await Container.start(await prepare_image(SPEC, name="t"), SPEC, name=name,
                              mounts={"/mnt/x": tmp_path / "missing"})
    assert error.value.kind == "container_start_failed"
    assert not (tmp_path / "missing").exists()
    assert await docker("ps", "--all", "--quiet", "--filter", f"name={name}") == ""


async def test_join_moves_the_container_between_networks(container: Container) -> None:
    async def connected() -> bool:
        return "eth0" in (await container.shell("ls /sys/class/net")).split()

    assert await connected()
    await container.join(None)
    assert container.network is None and not await connected()
    await container.join(INTERNET)
    assert container.network == INTERNET and await connected()
    with pytest.raises(PhaseError, match="no-such-network"):
        await container.join("arktor-bench-no-such-network")
