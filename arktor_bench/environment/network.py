"""Networks for phases that allow no network. The container joins an internal network, which
reaches nowhere, and a proxy on it passes requests to the given hosts only."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Collection
from contextlib import asynccontextmanager
from dataclasses import dataclass
from urllib.parse import urlsplit

from arktor_bench.environment.docker import DockerError, docker, kill_client, spawn
from arktor_bench.models.result import PhaseError
from arktor_bench.utils.log import log

_PROXY_IMAGE = ("gogost/gost:3.3.3"
                "@sha256:f266f957c6e4f8d433ed23202a5745fa4969d08f3f0ef034fb9357345e16ad67")
_PROXY_PORT = 3128
_REFUSED = "bypass: "                  # how the proxy's debug log names a request it refused


@dataclass(frozen=True)
class Restricted:
    network: str                       # the internal network
    proxy: str                         # the proxy's container name
    address: str                       # the proxy's address there, so no name lookup is needed

    def env(self) -> dict[str, str]:
        """HTTP(S)_PROXY pointing at the proxy and NO_PROXY for loopback, in both cases: some
        clients read only the lower-case names."""
        url = f"http://{self.address}:{_PROXY_PORT}"
        env = {"HTTPS_PROXY": url, "HTTP_PROXY": url, "NO_PROXY": "localhost,127.0.0.1"}
        return {**env, **{key.lower(): value for key, value in env.items()}}

    async def denied(self) -> list[str]:
        """The hosts the proxy has refused, from its log; none if the log cannot be read."""
        try:
            proc = await spawn(["logs", self.proxy])
        except DockerError:
            return []
        try:
            out, err = await proc.communicate()
        finally:
            await kill_client(proc)
        hosts = set()
        for line in (out + err).decode(errors="replace").splitlines():
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if isinstance(entry, dict) and str(entry.get("msg", "")).startswith(_REFUSED):
                host = urlsplit(f"//{entry.get('host', '')}").hostname
                if host:
                    hosts.add(host)
        return sorted(hosts)


@asynccontextmanager
async def restricted_network(name: str, hosts: Collection[str]) -> AsyncIterator[Restricted]:
    """An internal network named after name, and a proxy on it that passes only requests to
    hosts. A host is a name, .domain for a domain and its subdomains, or *.domain for its
    subdomains alone.

    Both are removed on exit, even when the run is being cancelled; a container still on the
    network must be removed before that. Raises PhaseError if they cannot be set up.
    """
    network, proxy = f"{name}-net", f"{name}-proxy"
    address_of = "{{(index .NetworkSettings.Networks " + json.dumps(network) + ").IPAddress}}"
    ready = False
    try:
        await docker("network", "create", "--internal", "--label", "arktor-bench=1", network)
        await docker("run", "--detach", "--name", proxy, "--label", "arktor-bench=1",
                     _PROXY_IMAGE, "-D", "-L", f"http://:{_PROXY_PORT}?bypass=~{','.join(hosts)}")
        await docker("network", "connect", network, proxy)
        address = (await docker("container", "inspect", "--format", address_of, proxy)).strip()
        ready = True
    except DockerError as e:
        raise PhaseError("network_failed", str(e)) from e
    finally:
        if not ready:
            await asyncio.shield(_remove(network, proxy))
    try:
        yield Restricted(network, proxy, address)
    finally:
        await asyncio.shield(_remove(network, proxy))


async def _remove(network: str, proxy: str) -> None:
    """Remove the proxy, then the network. Either may not exist."""
    for args in (("rm", "--force", proxy), ("network", "rm", network)):
        try:
            await docker(*args)
        except DockerError as e:
            if "not found" not in str(e):    # a network that was never created
                log(f"warning: could not remove {args[-1]}: {e}")
