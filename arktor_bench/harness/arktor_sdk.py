"""arktor SDK methods: agent pipelines a developer builds on the arktor SDK and runs by their
own command. The pipeline reads the task's instruction on stdin and passes RecordingHooks the
configured record_file; that record becomes the trajectory."""

from __future__ import annotations

from pathlib import Path

from arktor_bench.config import HarnessInvocation
from arktor_bench.harness.arktor import Arktor, to_trajectory
from arktor_bench.harness.base import AgentCommand, AgentContext, AgentOutput
from arktor_bench.harness.toolchain import Package, interpreter


class ArktorSdk(Arktor):
    """Runs on arktor's toolchain: a leading python in the command is its interpreter, which
    has the SDK. The method's own code comes in through mounts. Only the exit code tells how the
    run ended."""

    name = "arktor_sdk"

    def __init__(self, method: str, config: HarnessInvocation) -> None:
        super().__init__(config)
        self.method = method
        self.record = (config.record_file or "").removeprefix("~/")   # checked by the config
        self.sessions = (self.record,)

    def command(self, ctx: AgentContext) -> AgentCommand:
        argv = list(self.config.command)
        if argv and argv[0] == "python" and isinstance(self.tool, Package):
            argv[0] = interpreter(self.name, self.tool)
        return AgentCommand([*argv, *self.config.args], stdin=ctx.task.instruction)

    def parse(self, agent_dir: Path) -> AgentOutput:
        record = agent_dir / "sessions" / self.record
        if not record.is_file():
            raise ValueError(f"no record at ~/{self.record}: the method must pass RecordingHooks "
                             "that path")
        return AgentOutput(trajectory=to_trajectory(record, self.version or "unknown",
                                                    f"{self.name}.{self.method}"))
