"""Runs the task's solution/solve.sh in place of an agent: checks everything except the agent."""

from __future__ import annotations

from pathlib import Path

from arktor_bench.harness.base import AgentCommand, AgentContext, AgentOutput, Harness
from arktor_bench.models.result import PhaseError
from arktor_bench.utils.files import script_command


class Oracle(Harness):
    name = "oracle"

    async def setup(self, ctx: AgentContext) -> None:
        solution = ctx.task.dir / "solution"
        if not (solution / "solve.sh").is_file():
            raise PhaseError("solution_missing", f"{solution}/solve.sh not found")
        await ctx.container.copy_in(solution, "/solution", owner=ctx.user)
        await ctx.container.shell("chmod +x /solution/solve.sh")

    def env_vars(self, ctx: AgentContext) -> dict[str, str]:
        return {"DEBIAN_FRONTEND": "noninteractive"}   # apt in solve.sh never stops to ask

    def command(self, ctx: AgentContext) -> AgentCommand:
        return AgentCommand(script_command(ctx.task.dir / "solution" / "solve.sh",
                                           "/solution/solve.sh"))

    def parse(self, agent_dir: Path) -> AgentOutput:
        return AgentOutput(trajectory=None)
