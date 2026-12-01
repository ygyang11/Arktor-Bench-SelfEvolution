"""arktor, run headless. The interaction record its RecordingHooks writes becomes the
trajectory; the JSON events it prints tell how the run ended."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

from arktor_bench.harness.base import (
    AgentCommand,
    AgentContext,
    AgentOutput,
    Harness,
    as_dict,
    read_jsonl,
    read_text,
    url_host,
)
from arktor_bench.harness.errors import classify
from arktor_bench.harness.toolchain import Package
from arktor_bench.models.result import ErrorInfo
from arktor_bench.trajectory.atif import Agent, Metrics, ToolCall, Trajectory
from arktor_bench.trajectory.builder import TrajectoryBuilder, tool_call, usage

_RECORD = ".arktor-bench/arktor.record.jsonl"   # under $HOME
_STATUS = re.compile(r"<status>\s*(\w+)\s*</status>")   # in a goal evaluator's reply
# The APIs of the providers arktor speaks to, and where tiktoken fetches the encodings arktor
# loads at start.
_HOSTS = {"api.openai.com", "api.anthropic.com", "openaipublic.blob.core.windows.net"}


def _metrics(raw: Any) -> Metrics | None:
    """One call's metrics. arktor's prompt tokens already include the cached ones."""
    if not isinstance(raw, dict):
        return None
    return usage(prompt=raw.get("prompt_tokens"), completion=raw.get("completion_tokens"),
                 cached=raw.get("cache_read_tokens"), reasoning=raw.get("reasoning_tokens"))


def _tool_calls(message: dict[str, Any]) -> list[ToolCall]:
    return [tool_call(str(call.get("id")), str(call.get("name", "")), call.get("arguments"))
            for call in message.get("tool_calls") or [] if isinstance(call, dict)]


def _subagent_name(parent: str, call: ToolCall, spawned: dict[str, int]) -> str | None:
    """The name a sub_agent call gives the agent it starts: the parent's name, the agent type,
    and how many of that type the parent has started."""
    agent_type = call.arguments.get("agent_type")
    if call.function_name != "sub_agent" or not isinstance(agent_type, str):
        return None
    spawned[agent_type] = spawned.get(agent_type, 0) + 1
    return f"{parent}.sub.{agent_type}.{spawned[agent_type]}"


def _messages(entry: dict[str, Any], role: str) -> list[str]:
    """The messages of a role in a call's request."""
    messages = as_dict(entry.get("request")).get("messages") or []
    return [m["content"] for m in messages if isinstance(m, dict) and m.get("role") == role
            and isinstance(m.get("content"), str)]


def _tools(entry: dict[str, Any]) -> list[dict[str, Any]] | None:
    """The tool definitions in a call's request, or None if it offered none."""
    tools = as_dict(entry.get("request")).get("tools")
    if not isinstance(tools, list):
        return None
    return [tool for tool in tools if isinstance(tool, dict)] or None


class _Record:
    """The record split by agent: each agent's entries in order, and the agents it started."""

    def __init__(self, entries: list[dict[str, Any]]) -> None:
        self.entries: dict[str, list[dict[str, Any]]] = {}
        self.children: dict[str | None, list[str]] = {}
        for entry in entries:
            name = entry.get("agent_name")
            if not isinstance(name, str):
                continue
            if name not in self.entries:
                parent = entry.get("parent_agent_name")
                self.children.setdefault(parent if isinstance(parent, str) else None,
                                         []).append(name)
            self.entries.setdefault(name, []).append(entry)

    def convert(self, name: str, agent: Agent, *, embedded: bool = False) -> Trajectory | None:
        """One agent as a trajectory, with the agents it started embedded. The system messages
        and the tools of its first call are its system prompt and tool definitions. A user
        message is new when it first appears in a request; a goal continuation is one. The
        program's own calls, a compaction or a goal evaluation, become system steps."""
        entries = self.entries[name]
        calls = [e for e in entries if e.get("type") == "llm_call"]
        model = next((as_dict(c.get("response")).get("model") for c in calls), None)
        first = next((c for c in calls if as_dict(c.get("call")).get("kind") == "agent"), {})
        builder = TrajectoryBuilder(
            agent.model_copy(update={"model_name": model, "tool_definitions": _tools(first)}),
            trajectory_id=name if embedded else None)
        for content in _messages(first, "system"):
            builder.system(content, timestamp=first.get("created_at"))
        users: set[str] = set()
        spawned: dict[str, int] = {}
        starts: dict[str, str] = {}             # sub_agent call id -> the agent it started
        unlinked = set(self.children.get(name, []))
        for entry in entries:
            timestamp = entry.get("created_at")
            if entry.get("type") == "tool_result":
                result = as_dict(entry.get("result"))
                call_id = str(result.get("tool_call_id"))
                child = starts.pop(call_id, None)
                subagent = None
                if child in unlinked:
                    unlinked.discard(child)
                    subagent = self.convert(child, agent, embedded=True)
                builder.tool_result(call_id, str(result.get("content") or ""), subagent=subagent)
                continue
            if entry.get("type") != "llm_call":
                continue
            kind = as_dict(entry.get("call")).get("kind")
            response = as_dict(entry.get("response"))
            message = as_dict(response.get("message"))
            text, metrics = str(message.get("content") or ""), _metrics(response.get("usage"))
            if kind == "compact":
                builder.compaction(text, pre_tokens=metrics.prompt_tokens if metrics else None,
                                   timestamp=timestamp, metrics=metrics)
            elif kind != "agent":           # a goal evaluation, or a kind added later
                status = _STATUS.search(text)
                builder.system(text, timestamp=timestamp, metrics=metrics,
                               extra={str(kind): {"status": status[1]} if status else {}})
            else:
                for content in _messages(entry, "user"):
                    if content not in users:
                        users.add(content)
                        builder.user(content, timestamp=timestamp)
                tool_calls = _tool_calls(message)
                for call in tool_calls:
                    if (child_name := _subagent_name(name, call, spawned)) is not None:
                        starts[call.tool_call_id] = child_name
                builder.agent(message=text, tool_calls=tool_calls, metrics=metrics,
                              model_name=response.get("model"), timestamp=timestamp)
        for child in sorted(unlinked):          # started without a recorded result
            if (subagent := self.convert(child, agent, embedded=True)) is not None:
                builder.subagent(subagent)
        return builder.build()


def to_trajectory(path: Path, version: str, name: str = "arktor") -> Trajectory | None:
    """The record at path as a trajectory of its main agent, the one no other agent started.
    The record carries neither the agent's name nor arktor's version. None without a record."""
    record = _Record(list(read_jsonl(path)))
    roots = record.children.get(None, [])
    return record.convert(roots[0], Agent(name=name, version=version)) if roots else None


def _error(stream: list[dict[str, Any]]) -> ErrorInfo | None:
    """How the run failed by its own account: its final result event, if that is an error."""
    result = next((e for e in reversed(stream) if e.get("type") == "result"), None)
    if result is None or result.get("is_error") is not True:
        return None
    message = str(result.get("error") or "")
    return ErrorInfo(kind=classify(message) or "harness_error", message=message[-2000:])


class Arktor(Harness):
    name = "arktor"
    # app: the web and document tools it offers by default, such as web_search
    tool = Package(exe="arktor", requirement="arktor[cli,app]=={version}")
    default_version = "0.6.0"
    sessions: tuple[str, ...] = (_RECORD, ".arktor/sessions")

    def env_vars(self, ctx: AgentContext) -> dict[str, str]:
        """A configured model overrides the one in arktor.yaml; so do configured variables."""
        model = {"ARKTOR_LLM_MODEL": self.config.model} if self.config.model else {}
        return {**model, **super().env_vars(ctx)}

    async def inference_hosts(self, ctx: AgentContext) -> set[str]:
        """OpenAI's and Anthropic's APIs, tiktoken's encodings, and the llm base_url of the
        arktor.yaml arktor reads: the one ARKTOR_CONFIG names, else the workdir's, else
        ~/.arktor/arktor.yaml."""
        text = ""
        for path in (self._env.get("ARKTOR_CONFIG"), f"{ctx.workdir}/arktor.yaml",
                     "~/.arktor/arktor.yaml"):
            if path and (text := await read_text(ctx, path)):
                break
        try:
            config = as_dict(yaml.safe_load(text))
        except yaml.YAMLError:
            config = {}
        hosts = set(_HOSTS)
        if host := url_host(as_dict(config.get("llm")).get("base_url")):
            hosts.add(host)
        return hosts | await super().inference_hosts(ctx)

    def command(self, ctx: AgentContext) -> AgentCommand:
        """The task goes as an argument: arktor reads no stdin."""
        return AgentCommand([ctx.executable or "arktor", "-p", ctx.task.instruction,
                             "--output-format", "json",
                             "--record-file", f"{ctx.home.rstrip('/')}/{_RECORD}",
                             *self.config.args])

    def parse(self, agent_dir: Path) -> AgentOutput:
        stream = list(read_jsonl(agent_dir / "stdout.txt"))
        trajectory = to_trajectory(agent_dir / "sessions" / _RECORD, self.version or "unknown")
        return AgentOutput(trajectory=trajectory, error=_error(stream))
