from __future__ import annotations

from arktor_bench.config import HarnessConfigs, HarnessInvocation
from arktor_bench.harness.arktor import Arktor
from arktor_bench.harness.arktor_sdk import ArktorSdk
from arktor_bench.harness.base import Harness
from arktor_bench.harness.claude_code import ClaudeCode
from arktor_bench.harness.codex import Codex
from arktor_bench.harness.mini_swe_agent import MiniSweAgent
from arktor_bench.harness.nop import Nop
from arktor_bench.harness.oracle import Oracle

HARNESSES: dict[str, type[Harness]] = {
    cls.name: cls for cls in (Oracle, Nop, ClaudeCode, Codex, MiniSweAgent, Arktor)
}


def create_harness(name: str, configs: HarnessConfigs) -> Harness:
    """A harness by name: a built-in one, or arktor_sdk.<method> for a configured method."""
    method = HarnessConfigs.arktor_sdk_method(name)
    cls = HARNESSES.get(name)
    try:
        if method is not None:
            return ArktorSdk(method, configs.invocation(name))
        if cls is not None:
            # the oracle and nop take no configuration
            return cls(HarnessInvocation() if cls in (Oracle, Nop) else configs.invocation(name))
    except ValueError as e:                # e.g. an environment variable it needs is not set
        raise ValueError(f"harness '{name}': {e}") from e
    raise ValueError(f"unknown harness '{name}' (built in: {', '.join(sorted(HARNESSES))}, "
                     "or arktor_sdk.<method>)")


__all__ = ["HARNESSES", "Harness", "create_harness"]
