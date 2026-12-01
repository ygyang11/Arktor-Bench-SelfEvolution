from __future__ import annotations

from pathlib import Path

import pytest

from arktor_bench.environment import network
from arktor_bench.environment.container import Container
from arktor_bench.environment.docker import DockerError, docker, safe_name
from arktor_bench.environment.image import prepare_image
from arktor_bench.environment.network import Restricted, restricted_network
from arktor_bench.models.result import PhaseError
from arktor_bench.models.task import EnvironmentSpec

FIXTURE = Path(__file__).parents[1] / "fixtures" / "packs" / "general" / "T001_min"
SPEC = EnvironmentSpec(build_context=FIXTURE / "environment")
# Prints the HTTP status of a GET through the proxy in the environment, or "failed".
_FETCH = ("import sys, urllib.request\ntry:\n"
          "    print(urllib.request.urlopen(sys.argv[1], timeout=5).status)\n"
          "except urllib.error.HTTPError as e:\n    print(e.code)\n"
          "except OSError:\n    print('failed')\n")


async def _exists(*inspect: str) -> bool:
    try:
        await docker(*inspect)
    except DockerError:
        return False
    return True


def test_proxy_variables_come_in_both_cases() -> None:
    env = Restricted("n", "p", "172.18.0.2").env()
    assert env["HTTPS_PROXY"] == env["https_proxy"] == "http://172.18.0.2:3128"
    assert env["HTTP_PROXY"] == env["http_proxy"] == "http://172.18.0.2:3128"
    assert env["NO_PROXY"] == env["no_proxy"] == "localhost,127.0.0.1"


@pytest.mark.docker
async def test_the_proxy_passes_only_the_allowed_hosts(request: pytest.FixtureRequest) -> None:
    name = f"arktor-bench-{safe_name(request.node.name)}"
    image = await prepare_image(SPEC, name="t")
    await docker("run", "--detach", "--name", f"{name}-target", "--label", "arktor-bench=1",
                 image.ref, "python3", "-m", "http.server", "8000")
    try:
        address_of = '{{(index .NetworkSettings.Networks "bridge").IPAddress}}'
        target = (await docker("container", "inspect", "--format", address_of,
                               f"{name}-target")).strip()
        async with restricted_network(name, [target]) as restricted:
            client = await Container.start(image, SPEC, name=f"{name}-client")
            try:
                await client.join(restricted.network)

                async def fetch(url: str, *, proxied: bool = True) -> str:
                    env = restricted.env() if proxied else {}
                    result = await client.exec(["python3", "-c", _FETCH, url], env=env)
                    return result.stdout.strip()

                assert await fetch(f"http://{target}:8000/") == "200"
                assert await fetch("http://10.255.255.1:8000/") == "403"       # not allowed
                assert await fetch(f"http://{target}:8000/", proxied=False) == "failed"
                assert await restricted.denied() == ["10.255.255.1"]
            finally:
                await client.remove()
        assert not await _exists("network", "inspect", restricted.network)
        assert not await _exists("container", "inspect", restricted.proxy)
    finally:
        await docker("rm", "--force", f"{name}-target")


@pytest.mark.docker
async def test_a_failed_setup_leaves_nothing(monkeypatch: pytest.MonkeyPatch,
                                             request: pytest.FixtureRequest) -> None:
    name = f"arktor-bench-{safe_name(request.node.name)}"
    monkeypatch.setattr(network, "_PROXY_IMAGE", "arktor-bench/no-such-image:missing")
    with pytest.raises(PhaseError) as raised:
        async with restricted_network(name, ["example.com"]):
            pass
    assert raised.value.kind == "network_failed"
    assert not await _exists("network", "inspect", f"{name}-net")
    assert not await _exists("container", "inspect", f"{name}-proxy")
