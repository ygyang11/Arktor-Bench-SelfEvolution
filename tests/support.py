"""Reusable test infrastructure (not fixtures): a StructuredLLM stand-in, and a container
holding files, for harnesses that read their config."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from arktor_bench.datasets.task_dir import load_task
from arktor_bench.environment.container import Container, ExecResult
from arktor_bench.harness.base import AgentContext

_TASK = Path(__file__).parent / "fixtures" / "packs" / "general" / "T001_min"


class FakeLLM:
    """A StructuredLLM stand-in: returns canned instances of the schema it is handed.

    Each scripted response is a dict validated into the requested output model, a
    callable `out_type -> dict`, or an Exception to raise. Prompts/contexts are retained.
    """

    def __init__(self, scripted: Sequence[Any]) -> None:
        self._scripted = list(scripted)
        self.prompts: list[str] = []
        self.contexts: list[dict[str, object] | None] = []

    async def complete(self, prompt: str, out: type[BaseModel], *,
                       system: str | None = None,
                       context: dict[str, object] | None = None) -> BaseModel:
        self.prompts.append(prompt)
        self.contexts.append(context)
        item = self._scripted.pop(0) if self._scripted else {}
        if isinstance(item, Exception):
            raise item
        data = item(out) if callable(item) else item
        return out.model_validate(data, context=context)


class FileContainer(Container):
    """A container holding only the given files: cat prints one, and any other command fails."""

    def __init__(self, files: dict[str, str] | None = None) -> None:
        super().__init__("fake", "/app", "root")
        self.files = files or {}

    async def exec(self, argv: Sequence[str], **kwargs: Any) -> ExecResult:
        if len(argv) == 2 and argv[0] == "cat" and argv[1] in self.files:
            return ExecResult(0, self.files[argv[1]])
        return ExecResult(1)


def agent_context(files: dict[str, str] | None = None) -> AgentContext:
    """The context of an agent running as root in /app, with these files in its container."""
    return AgentContext(container=FileContainer(files), task=load_task(_TASK), user="root",
                        home="/root", workdir="/app", executable=None)
