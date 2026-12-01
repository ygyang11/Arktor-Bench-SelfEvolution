"""Claude Code, the official CLI, run headless. Its session files become the trajectory; the
stream-json it prints tells how the run ended."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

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
from arktor_bench.harness.toolchain import Binary, Release
from arktor_bench.models.result import ErrorInfo
from arktor_bench.trajectory.atif import Agent, Metrics, Trajectory
from arktor_bench.trajectory.builder import TrajectoryBuilder, tool_call, usage
from arktor_bench.utils.fetch import read_url

_RELEASES = "https://downloads.claude.ai/claude-code-releases"
_PLATFORMS = {"amd64": "linux-x64", "arm64": "linux-arm64"}   # the glibc builds
_PROJECTS = ".claude/projects"                                  # under $HOME
_TRUE = ("1", "true", "yes", "on")     # how Claude Code reads a variable that turns a thing on


def _release(version: str, arch: str) -> Release:
    """The binary for this version and architecture, checked against the release manifest."""
    platform = _PLATFORMS[arch]
    manifest = json.loads(read_url(f"{_RELEASES}/{version}/manifest.json"))
    return Release(url=f"{_RELEASES}/{version}/{platform}/claude",
                   sha256=manifest["platforms"][platform]["checksum"])


def _text(content: Any) -> str:
    """The text of message or tool result content: a string, or its text blocks joined, with a
    placeholder for each image."""
    if isinstance(content, str):
        return content
    parts = []
    for block in content if isinstance(content, list) else []:
        kind = block.get("type") if isinstance(block, dict) else None
        if kind == "text":
            parts.append(str(block.get("text", "")))
        elif kind == "image":
            parts.append("[image]")
    return "\n\n".join(parts)


def _metrics(raw: Any) -> Metrics | None:
    """One call's metrics from its API usage. The prompt counts cache reads and writes too."""
    if not isinstance(raw, dict):
        return None
    cached = raw.get("cache_read_input_tokens") or 0
    prompt = (raw.get("input_tokens") or 0) + cached + (raw.get("cache_creation_input_tokens") or 0)
    return usage(prompt=prompt, completion=raw.get("output_tokens"), cached=cached,
                 reasoning=as_dict(raw.get("output_tokens_details")).get("thinking_tokens"))


def _events(path: Path) -> list[dict[str, Any]]:
    """The session's events, each once: a resumed session can repeat some. User and assistant
    events without a message are left out."""
    seen: set[str] = set()
    events = []
    for event in read_jsonl(path):
        uuid = event.get("uuid")
        if isinstance(uuid, str):
            if uuid in seen:
                continue
            seen.add(uuid)
        if isinstance(event.get("message"), dict) or event.get("type") not in ("user", "assistant"):
            events.append(event)
    return events


def _message_id(event: dict[str, Any]) -> str:
    return str(event["message"].get("id") or event.get("uuid"))


def _written_by_cli(event: dict[str, Any]) -> bool:
    """An assistant message the CLI wrote itself, such as an API error, not a model response."""
    return bool(event["message"].get("model") == "<synthetic>")


def _agent_step(builder: TrajectoryBuilder, events: list[dict[str, Any]]) -> None:
    """One LLM response, from the events it was written as, one per content block. The usage
    comes from the last of them: it is updated as the response streams."""
    texts, thoughts, calls = [], [], []
    for event in events:
        for block in event["message"].get("content") or []:
            kind = block.get("type") if isinstance(block, dict) else None
            if kind == "text":
                texts.append(str(block.get("text", "")))
            elif kind == "thinking":
                thoughts.append(str(block.get("thinking", "")))
            elif kind == "tool_use" and isinstance(block.get("id"), str):
                calls.append(tool_call(block["id"], str(block.get("name", "")), block.get("input")))
    first = events[0]
    builder.agent(message="\n\n".join(t for t in texts if t.strip()),
                  reasoning="\n\n".join(t for t in thoughts if t.strip()),
                  tool_calls=calls, metrics=_metrics(events[-1]["message"].get("usage")),
                  model_name=first["message"].get("model"), timestamp=first.get("timestamp"))


def _subagent_id(event: dict[str, Any]) -> str | None:
    """The subagent a tool result came back from, if it names one."""
    agent_id = as_dict(event.get("toolUseResult")).get("agentId")
    return agent_id if isinstance(agent_id, str) else None


def _convert(path: Path, subagents: Path, trajectory_id: str | None = None) -> Trajectory | None:
    """A session file as a trajectory, with the subagents it ran embedded. Their sessions are
    in subagents/, named after their agent id; one that is resumed is embedded once. The main
    session also embeds those that returned no result, as when the run was killed first."""
    events = _events(path)
    responses: dict[str, list[dict[str, Any]]] = {}   # message id -> the events it was split into
    for event in events:
        if event.get("type") == "assistant" and not _written_by_cli(event):
            responses.setdefault(_message_id(event), []).append(event)
    version = next((e["version"] for e in events if isinstance(e.get("version"), str)), "unknown")
    session_id = next((e["sessionId"] for e in events if isinstance(e.get("sessionId"), str)),
                      None)
    model = next((r[0]["message"].get("model") for r in responses.values()), None)
    builder = TrajectoryBuilder(Agent(name="claude_code", version=version, model_name=model),
                                session_id=session_id, trajectory_id=trajectory_id)
    converted: dict[str, Trajectory | None] = {}       # agent id -> its subagent trajectory
    compaction: dict[str, Any] = {}                    # a compaction's metadata, until its summary
    for event in events:
        if event.get("type") == "assistant" and _written_by_cli(event):
            builder.system(_text(event["message"].get("content")), timestamp=event.get("timestamp"))
        elif event.get("type") == "assistant" and _message_id(event) in responses:
            _agent_step(builder, responses.pop(_message_id(event)))
        elif event.get("type") == "system" and event.get("subtype") == "compact_boundary":
            compaction = event.get("compactMetadata") or {}
        elif event.get("type") == "user":
            content = event["message"].get("content")
            results = [block for block in content if isinstance(block, dict)
                       and block.get("type") == "tool_result"] if isinstance(content, list) else []
            agent_id = _subagent_id(event) if len(results) == 1 else None
            if agent_id is not None and agent_id not in converted:
                session = subagents / f"agent-{agent_id}.jsonl"
                converted[agent_id] = (_convert(session, subagents, agent_id)
                                       if session.is_file() else None)
            for block in results:
                builder.tool_result(str(block.get("tool_use_id", "")), _text(block.get("content")),
                                    subagent=converted.get(agent_id) if agent_id else None)
            text = _text(content)
            if event.get("isCompactSummary"):
                builder.compaction(text, trigger=compaction.get("trigger"),
                                   pre_tokens=compaction.get("preTokens"),
                                   timestamp=event.get("timestamp"))
                compaction = {}
            elif text.strip():
                builder.user(text, timestamp=event.get("timestamp"))
    if trajectory_id is None:                          # the main session
        for session in sorted(subagents.glob("agent-*.jsonl")):
            agent_id = session.stem.removeprefix("agent-")
            if agent_id in converted:
                continue
            if (subagent := _convert(session, subagents, agent_id)) is not None:
                builder.subagent(subagent)             # it returned no result
    return builder.build()


def to_trajectory(projects: Path, session_id: str | None = None) -> Trajectory | None:
    """The run's session under projects as a trajectory: the one with session_id, or else the
    only one. None if there is none, or several and no id to choose by."""
    sessions = sorted(projects.glob("*/*.jsonl"))
    path = next((p for p in sessions if p.stem == session_id), None)
    if path is None and len(sessions) == 1:
        path = sessions[0]
    if path is None:
        return None
    return _convert(path, path.with_suffix("") / "subagents")


def _session_id(stream: list[dict[str, Any]]) -> str | None:
    return next((e["session_id"] for e in stream if isinstance(e.get("session_id"), str)), None)


def _error(stream: list[dict[str, Any]]) -> ErrorInfo | None:
    """How the run failed by its own account: the final result event, or else the last error
    event. None if it reported no failure."""
    result = next((event for event in reversed(stream) if event.get("type") == "result"), None)
    if result is not None:
        subtype = str(result.get("subtype", ""))
        if result.get("is_error") is not True and not subtype.startswith("error"):
            return None
        message = str(result.get("result") or subtype)
        if subtype.startswith("error_max"):              # turns or budget
            kind = "max_turns"
        elif subtype.startswith("error"):
            kind = classify(message) or subtype
        else:
            kind = classify(message) or "harness_error"
        return ErrorInfo(kind=kind, message=message[-2000:])
    error = next((event for event in reversed(stream) if event.get("type") == "error"), None)
    if error is None:
        return None
    message = json.dumps(error, ensure_ascii=False)
    return ErrorInfo(kind=classify(message) or "harness_error", message=message[-2000:])


class ClaudeCode(Harness):
    name = "claude_code"
    tool = Binary(exe="claude", release=_release)
    default_version = "2.1.331"
    sessions = (_PROJECTS,)

    def env_vars(self, ctx: AgentContext) -> dict[str, str]:
        """IS_SANDBOX lets root skip permission prompts. The toolchain is read-only, so updates
        and other background traffic are turned off. Configured variables override these."""
        return {"IS_SANDBOX": "1", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
                **super().env_vars(ctx)}

    async def inference_hosts(self, ctx: AgentContext) -> set[str]:
        """Also Anthropic's API, the URLs in the env of settings.json, and Bedrock's endpoint
        when that env or env_vars turns it on."""
        config_dir = self._env.get("CLAUDE_CONFIG_DIR", "~/.claude")
        try:
            settings = as_dict(json.loads(await read_text(ctx, f"{config_dir}/settings.json")))
        except ValueError:
            settings = {}
        env = {**as_dict(settings.get("env")), **self._env}
        hosts = {host for value in env.values() if (host := url_host(value))}
        hosts.add("api.anthropic.com")
        region = env.get("AWS_REGION")
        if str(env.get("CLAUDE_CODE_USE_BEDROCK", "")).lower() in _TRUE and isinstance(region, str):
            hosts.add(f"bedrock-runtime.{region}.amazonaws.com")
        return hosts | await super().inference_hosts(ctx)

    def command(self, ctx: AgentContext) -> AgentCommand:
        argv = [ctx.executable or "claude", "--print", "--verbose", "--output-format",
                "stream-json", "--dangerously-skip-permissions"]
        if self.config.model:
            argv += ["--model", self.config.model]
        return AgentCommand([*argv, *self.config.args], stdin=ctx.task.instruction)

    def parse(self, agent_dir: Path) -> AgentOutput:
        stream = list(read_jsonl(agent_dir / "stdout.txt"))
        trajectory = to_trajectory(agent_dir / "sessions" / _PROJECTS, _session_id(stream))
        return AgentOutput(trajectory=trajectory, error=_error(stream))
