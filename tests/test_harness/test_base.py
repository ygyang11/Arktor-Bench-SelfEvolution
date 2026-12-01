from __future__ import annotations

from pathlib import Path

import pytest
from support import agent_context

from arktor_bench.config import HarnessInvocation
from arktor_bench.harness.base import (
    AgentCommand,
    AgentContext,
    AgentOutput,
    Harness,
    expand_home,
    url_host,
)


class _Echo(Harness):
    name = "echo"

    def command(self, ctx: AgentContext) -> AgentCommand:
        return AgentCommand(["echo"])

    def parse(self, agent_dir: Path) -> AgentOutput:
        return AgentOutput(trajectory=None)


def test_expand_home() -> None:
    assert expand_home("~/.codex/auth.json", "/home/u") == "/home/u/.codex/auth.json"
    assert expand_home("~", "/home/u") == "/home/u"
    assert expand_home("/etc/x", "/home/u") == "/etc/x"


@pytest.mark.parametrize(("env_vars", "message"), [
    ({"KEY": "${ARKTOR_TEST_UNSET}"}, "ARKTOR_TEST_UNSET is not set"),
    ({"MY KEY": "x"}, "invalid environment variable name"),
    ({"KEY": "a\nb"}, "KEY has a line break"),
])
def test_env_vars_are_checked_when_the_harness_is_created(monkeypatch: pytest.MonkeyPatch,
                                                          env_vars: dict[str, str],
                                                          message: str) -> None:
    monkeypatch.delenv("ARKTOR_TEST_UNSET", raising=False)
    with pytest.raises(ValueError, match=message):
        _Echo(HarnessInvocation(env_vars=env_vars))


def test_url_host() -> None:
    assert url_host("https://relay.example.com/v1") == "relay.example.com"
    assert url_host("http://10.0.0.5:8000") == "10.0.0.5"
    for value in ("relay.example.com", "/opt/src", "ftp://example.com", "http://", 3, None):
        assert url_host(value) is None


async def test_inference_hosts_are_the_urls_in_env_vars_and_the_allowed_ones() -> None:
    harness = _Echo(HarnessInvocation(env_vars={"BASE_URL": "https://relay.example.com/v1",
                                                "SRC": "/opt/src"},
                                      allowed_hosts=[".internal.example"]))
    assert await harness.inference_hosts(agent_context()) == {"relay.example.com",
                                                              ".internal.example"}
