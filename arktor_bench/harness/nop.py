"""Does nothing in place of an agent: the tests then run on the task as given, and should fail."""

from __future__ import annotations

from pathlib import Path

from arktor_bench.harness.base import AgentCommand, AgentContext, AgentOutput, Harness


class Nop(Harness):
    name = "nop"

    async def setup(self, ctx: AgentContext) -> None:
        """Nothing to copy in."""

    def env_vars(self, ctx: AgentContext) -> dict[str, str]:
        return {}

    def command(self, ctx: AgentContext) -> AgentCommand:
        return AgentCommand(["true"])

    def parse(self, agent_dir: Path) -> AgentOutput:
        return AgentOutput(trajectory=None)
