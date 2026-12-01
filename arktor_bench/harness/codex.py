"""Codex, OpenAI's CLI, run with codex exec. Its rollout files become the trajectory; the JSON
events it prints tell how the run ended."""

from __future__ import annotations

import json
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import certifi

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
from arktor_bench.harness.toolchain import Bundle, Release, mount_point
from arktor_bench.models.result import ErrorInfo
from arktor_bench.trajectory.atif import Agent, Metrics, ToolCall, Trajectory
from arktor_bench.trajectory.builder import TrajectoryBuilder, tool_call, usage
from arktor_bench.utils.fetch import read_url

_RELEASE = "https://api.github.com/repos/openai/codex/releases/tags/rust-v{version}"
_TARGETS = {"amd64": "x86_64-unknown-linux-musl", "arm64": "aarch64-unknown-linux-musl"}  # static
_SESSIONS = ".codex/sessions"      # under $HOME
_OPENAI_HOSTS = {"api.openai.com", "chatgpt.com", "auth.openai.com"}   # the API, a ChatGPT login
# codex's own requests trust the image's CA certificates, which some task images lack
_CA_FILE = mount_point("codex-ca.pem")


def _release(version: str, arch: str) -> Release:
    """The package for this version and architecture, with the digest GitHub publishes: the
    static binary and the helpers it runs from beside it, such as codex-code-mode-host for its
    shell tool, laid out as npm installs them."""
    release = json.loads(read_url(_RELEASE.format(version=version)))
    asset = {a["name"]: a for a in release["assets"]}[f"codex-package-{_TARGETS[arch]}.tar.gz"]
    return Release(url=asset["browser_download_url"],
                   sha256=asset["digest"].removeprefix("sha256:"))


def _text(content: Any) -> str:
    """The text of message content or tool output: a string, or its text items joined, with a
    placeholder for each image."""
    if isinstance(content, str):
        return content
    parts = []
    for item in content if isinstance(content, list) else []:
        kind = item.get("type") if isinstance(item, dict) else None
        if kind in ("input_text", "output_text", "summary_text"):
            parts.append(str(item.get("text", "")))
        elif kind == "input_image":
            parts.append("[image]")
    return "\n\n".join(parts)


def _metrics(info: Any) -> Metrics | None:
    """One call's metrics from a token_count event. Input tokens include the cached ones, and
    output tokens the reasoning ones unless the event says they do not."""
    last = as_dict(info).get("last_token_usage")
    if not isinstance(last, dict):
        return None
    completion, reasoning = last.get("output_tokens"), last.get("reasoning_output_tokens")
    if info.get("last_usage_includes_reasoning") is False and completion is not None:
        completion += reasoning or 0
    return usage(prompt=last.get("input_tokens"), completion=completion,
                 cached=last.get("cached_input_tokens"), reasoning=reasoning)


def _tool_call(item: dict[str, Any]) -> ToolCall:
    """A function call's arguments are a JSON object in a string; a custom tool's input is free
    text; a web search, which the model service runs itself, has its action."""
    if item.get("type") == "web_search_call":
        return tool_call(str(item.get("id")), "web_search", as_dict(item.get("action")))
    raw = item.get("arguments") if item.get("type") == "function_call" else item.get("input")
    if item.get("type") == "function_call" and isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            pass
    return tool_call(str(item.get("call_id")), str(item.get("name", "")), raw)


@dataclass
class _Rollout:
    thread_id: str
    version: str                       # of the CLI that wrote it
    model: str | None                  # of its first turn
    parent: str | None                 # the thread that spawned it, for a subagent
    agent_path: str | None             # the name it was spawned under
    tools: list[dict[str, Any]]        # the tool definitions it was given
    records: list[dict[str, Any]]
    children: list[_Rollout] = field(default_factory=list)


def _rollout(path: Path) -> _Rollout | None:
    """A rollout file, or None if it has no session_meta naming its thread."""
    records = list(read_jsonl(path))
    payloads = [(r.get("type"), r["payload"]) for r in records
                if isinstance(r.get("payload"), dict)]
    meta: dict[str, Any] = next((p for kind, p in payloads if kind == "session_meta"), {})
    if not isinstance(meta.get("id"), str):
        return None
    model = next((p["model"] for kind, p in payloads
                  if kind == "turn_context" and isinstance(p.get("model"), str)), None)
    tools = [tool for kind, p in payloads
             if kind == "response_item" and p.get("type") == "additional_tools"
             and isinstance(p.get("tools"), list) for tool in p["tools"] if isinstance(tool, dict)]
    spawn = as_dict(as_dict(as_dict(meta.get("source")).get("subagent")).get("thread_spawn"))
    return _Rollout(meta["id"], str(meta.get("cli_version") or "unknown"), model,
                    spawn.get("parent_thread_id"), spawn.get("agent_path"), tools, records)


def _subagent_name(output: str) -> str | None:
    """The task name in a spawn_agent result, which is the spawned agent's path."""
    try:
        result = json.loads(output)
    except ValueError:
        return None
    name = as_dict(result).get("task_name")
    return name if isinstance(name, str) else None


@dataclass
class _Response:
    """The output of one model call so far; the call's token_count event ends it. What arrives
    before then waits: the call's tool results, and messages to the agent."""

    timestamp: str | None
    model: str | None
    texts: list[str] = field(default_factory=list)
    reasoning: list[str] = field(default_factory=list)
    calls: list[ToolCall] = field(default_factory=list)
    results: list[tuple[str, str, Trajectory | None]] = field(default_factory=list)
    messages: list[tuple[str, str, str | None]] = field(default_factory=list)  # role, text, time


class _Converter:
    """One rollout as a trajectory, with the subagents it spawned embedded. A tool usually
    returns before the call that made it is over, so its output waits for the call's step."""

    def __init__(self, rollout: _Rollout, *, embedded: bool) -> None:
        self.rollout = rollout
        self.model = rollout.model
        self.builder = TrajectoryBuilder(
            Agent(name="codex", version=rollout.version, model_name=rollout.model,
                  tool_definitions=rollout.tools or None),
            session_id=rollout.thread_id, trajectory_id=rollout.thread_id if embedded else None)
        self.response: _Response | None = None
        self.unlinked = {child.agent_path: child for child in rollout.children}
        self.total: Any = None             # the running token total, to tell repeated counts

    def convert(self) -> Trajectory | None:
        for record in self.rollout.records:
            payload = record.get("payload")
            if isinstance(payload, dict):
                self._record(record.get("type"), payload, record.get("timestamp"))
        self._finish()
        for child in self.unlinked.values():           # spawned without a recorded result
            if (subagent := _Converter(child, embedded=True).convert()) is not None:
                self.builder.subagent(subagent)
        return self.builder.build()

    def _record(self, kind: Any, payload: dict[str, Any], timestamp: str | None) -> None:
        if kind == "turn_context" and isinstance(payload.get("model"), str):
            self.model = payload["model"]
        elif kind == "event_msg" and payload.get("type") == "token_count":
            self._token_count(payload.get("info"), timestamp)
        elif kind == "compacted":
            self._finish()
            self.builder.compaction(str(payload.get("message", "")), timestamp=timestamp)
        elif kind == "response_item":
            self._item(payload, timestamp)

    def _item(self, item: dict[str, Any], timestamp: str | None) -> None:
        kind = item.get("type")
        model_output = kind in ("reasoning", "function_call", "custom_tool_call",
                                "web_search_call") or (
            kind == "message" and item.get("role") == "assistant")
        if model_output:
            if self.response is None:
                self.response = _Response(timestamp, self.model)
            if kind == "message":
                self.response.texts.append(_text(item.get("content")))
            elif kind == "reasoning":
                self.response.reasoning.append(_text(item.get("summary")))
            else:
                self.response.calls.append(_tool_call(item))
        elif kind in ("function_call_output", "custom_tool_call_output"):
            self._tool_output(str(item.get("call_id")), _text(item.get("output")))
        elif kind in ("message", "agent_message"):
            text = _text(item.get("content"))
            role = "developer" if item.get("role") == "developer" else "user"
            if not text.strip():
                return
            if self.response is not None:
                self.response.messages.append((role, text, timestamp))
            else:
                self._message(role, text, timestamp)

    def _message(self, role: str, text: str, timestamp: str | None) -> None:
        """A developer message is from the agent's own program; any other is to the agent, from
        the user or another agent."""
        if role == "developer":
            self.builder.system(text, timestamp=timestamp)
        else:
            self.builder.user(text, timestamp=timestamp)

    def _token_count(self, info: Any, timestamp: str | None) -> None:
        """A token count with a new total ends a model call; one that repeats the last total,
        as sent when only the rate limits change, does not. A call that left no output, as when
        it was interrupted, still becomes a step, to keep its tokens."""
        if not isinstance(info, dict) or info.get("total_token_usage") == self.total:
            return
        self.total = info.get("total_token_usage")
        if self.response is None:
            self.response = _Response(timestamp, self.model)
        self._finish(_metrics(info))

    def _tool_output(self, call_id: str, text: str) -> None:
        child = self.unlinked.pop(_subagent_name(text), None)
        subagent = _Converter(child, embedded=True).convert() if child is not None else None
        if self.response is not None and any(c.tool_call_id == call_id
                                             for c in self.response.calls):
            self.response.results.append((call_id, text, subagent))
        else:
            self.builder.tool_result(call_id, text, subagent=subagent)

    def _finish(self, metrics: Metrics | None = None) -> None:
        """End the model call in progress, if any: its step, then what waited for it."""
        response, self.response = self.response, None
        if response is None:
            return
        self.builder.agent(message="\n\n".join(t for t in response.texts if t.strip()),
                           reasoning="\n\n".join(t for t in response.reasoning if t.strip()),
                           tool_calls=response.calls, metrics=metrics,
                           model_name=response.model, timestamp=response.timestamp)
        for call_id, text, subagent in response.results:
            self.builder.tool_result(call_id, text, subagent=subagent)
        for role, text, timestamp in response.messages:
            self._message(role, text, timestamp)


def to_trajectory(sessions: Path, thread_id: str | None = None) -> Trajectory | None:
    """The run's main thread under sessions as a trajectory, with its subagents: the thread
    thread_id, or else the only thread nothing spawned. None if there is none, or several."""
    rollouts = [r for path in sorted(sessions.rglob("*.jsonl")) if (r := _rollout(path))]
    by_id = {rollout.thread_id: rollout for rollout in rollouts}
    for rollout in rollouts:
        if rollout.parent in by_id:
            by_id[rollout.parent].children.append(rollout)
    roots = [r for r in rollouts if r.parent not in by_id]
    root = by_id.get(thread_id) if thread_id else None
    if root is None and len(roots) == 1:
        root = roots[0]
    return _Converter(root, embedded=False).convert() if root is not None else None


def _thread_id(stream: list[dict[str, Any]]) -> str | None:
    return next((e["thread_id"] for e in stream
                 if e.get("type") == "thread.started" and isinstance(e.get("thread_id"), str)),
                None)


def _error(stream: list[dict[str, Any]]) -> ErrorInfo | None:
    """How the run failed by its own account: the last of its turn and error events, unless
    that is a completed turn."""
    last = next((e for e in reversed(stream)
                 if e.get("type") in ("turn.completed", "turn.failed", "error")), None)
    if last is None or last.get("type") == "turn.completed":
        return None
    error = last.get("error")
    message = error.get("message") if isinstance(error, dict) else last.get("message")
    message = str(message or json.dumps(last, ensure_ascii=False))
    kind = classify(json.dumps(last, ensure_ascii=False)) or "harness_error"
    return ErrorInfo(kind=kind, message=message[-2000:])


class Codex(Harness):
    name = "codex"
    tool = Bundle(exe="codex", release=_release)
    default_version = "0.171.0"
    sessions = (_SESSIONS,)

    def mounts(self) -> dict[str, Path]:
        """Also certifi's CA bundle, for codex's own requests."""
        return {**super().mounts(), _CA_FILE: Path(certifi.where())}

    def env_vars(self, ctx: AgentContext) -> dict[str, str]:
        """CODEX_CA_CERTIFICATE points codex's own requests at that bundle, leaving the commands
        it runs to the image's certificates; the configuration may set it otherwise."""
        return {"CODEX_CA_CERTIFICATE": _CA_FILE, **super().env_vars(ctx)}

    async def inference_hosts(self, ctx: AgentContext) -> set[str]:
        """Also OpenAI's API, ChatGPT's for a ChatGPT login, and the base_url of each model
        provider in config.toml."""
        codex_home = self._env.get("CODEX_HOME", "~/.codex")
        try:
            config = tomllib.loads(await read_text(ctx, f"{codex_home}/config.toml"))
        except tomllib.TOMLDecodeError:
            config = {}
        urls = [as_dict(provider).get("base_url")
                for provider in as_dict(config.get("model_providers")).values()]
        hosts = {host for url in urls if (host := url_host(url))}
        return _OPENAI_HOSTS | hosts | await super().inference_hosts(ctx)

    def command(self, ctx: AgentContext) -> AgentCommand:
        argv = [ctx.executable or "codex", "exec", "--json",
                "--dangerously-bypass-approvals-and-sandbox", "--skip-git-repo-check"]
        if self.config.model:
            argv += ["--model", self.config.model]
        return AgentCommand([*argv, *self.config.args], stdin=ctx.task.instruction)

    def parse(self, agent_dir: Path) -> AgentOutput:
        stream = list(read_jsonl(agent_dir / "stdout.txt"))
        trajectory = to_trajectory(agent_dir / "sessions" / _SESSIONS, _thread_id(stream))
        return AgentOutput(trajectory=trajectory, error=_error(stream))
