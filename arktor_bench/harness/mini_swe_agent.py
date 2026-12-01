"""mini-swe-agent, a small agent on litellm. The trajectory file it saves after every step
becomes the trajectory and tells how the run ended."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from arktor_bench.harness.base import AgentCommand, AgentContext, AgentOutput, Harness, as_dict
from arktor_bench.harness.errors import classify
from arktor_bench.harness.toolchain import Package
from arktor_bench.models.result import ErrorInfo
from arktor_bench.trajectory.atif import Agent, Metrics, ToolCall, Trajectory
from arktor_bench.trajectory.builder import TrajectoryBuilder, tool_call, usage

_OUTPUT = ".arktor-bench/mini.traj.json"   # under $HOME
# The exit statuses that are not a submitted task: the agent's own limits, or the type of the
# exception that stopped it, most of them litellm's.
_EXIT_KINDS = {
    "LimitsExceeded": "max_turns",
    "TimeExceeded": "timeout",
    "AuthenticationError": "auth_failed",
    "NotFoundError": "model_not_found",
    "RateLimitError": "rate_limited",
    "ContextWindowExceededError": "context_exceeded",
    "APIConnectionError": "connection_error",
    "Timeout": "connection_error",
    "InternalServerError": "server_error",
    "ServiceUnavailableError": "overloaded",
}

_LITELLM = "litellm[mcp]==1.108.5"   # pinned, as the hosts below are its defaults

# The API host of each LiteLLM provider a model name can pick by its prefix, as LiteLLM sets it
# when no api_base is given.
_PROVIDER_HOSTS = {
    "openai": "api.openai.com",
    "anthropic": "api.anthropic.com",
    "deepseek": "api.deepseek.com",
    "moonshot": "api.moonshot.ai",
    "openrouter": "openrouter.ai",
    "gemini": "generativelanguage.googleapis.com",
    "xai": "api.x.ai",
    "groq": "api.groq.com",
    "mistral": "api.mistral.ai",
    "together_ai": "api.together.ai",
    "fireworks_ai": "api.fireworks.ai",
    "dashscope": "dashscope.aliyuncs.com",
    "qwencloud": "dashscope-intl.aliyuncs.com",
    "zai": "api.z.ai",
    "volcengine": "ark.cn-beijing.volces.com",
    "minimax": "api.minimax.io",
    "xiaomi_mimo": "api.xiaomimimo.com",
}


def _text(content: Any) -> str:
    """The text of message content: a string, or its text parts joined, with a placeholder for
    each image."""
    if isinstance(content, str):
        return content
    parts = []
    for part in content if isinstance(content, list) else []:
        kind = part.get("type") if isinstance(part, dict) else None
        if kind == "text":
            parts.append(str(part.get("text", "")))
        elif kind == "image_url":
            parts.append("[image]")
    return "\n\n".join(parts)


def _metrics(raw: Any) -> Metrics | None:
    """One call's metrics from the usage in the litellm response saved with it."""
    if not isinstance(raw, dict):
        return None
    return usage(prompt=raw.get("prompt_tokens"), completion=raw.get("completion_tokens"),
                 cached=as_dict(raw.get("prompt_tokens_details")).get("cached_tokens"),
                 reasoning=as_dict(raw.get("completion_tokens_details")).get("reasoning_tokens"))


def _tool_calls(message: dict[str, Any]) -> list[ToolCall]:
    calls = []
    for call in message.get("tool_calls") or []:
        if not isinstance(call, dict):
            continue
        function = as_dict(call.get("function"))
        raw = function.get("arguments")
        try:
            arguments = json.loads(raw) if isinstance(raw, str) else raw
        except ValueError:
            arguments = raw
        calls.append(tool_call(str(call.get("id")), str(function.get("name", "")), arguments))
    return calls


def _timestamp(extra: dict[str, Any]) -> str | None:
    seconds = extra.get("timestamp")
    if isinstance(seconds, bool) or not isinstance(seconds, int | float):
        return None
    return datetime.fromtimestamp(seconds, UTC).isoformat()


def _load(path: Path) -> dict[str, Any] | None:
    """The saved trajectory, or None if it is missing or not a JSON object."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def to_trajectory(data: dict[str, Any]) -> Trajectory | None:
    """The saved trajectory as an ATIF one. The system prompt and the exit message come from the
    agent's own program, so they are system steps."""
    info = as_dict(data.get("info"))
    model = as_dict(as_dict(info.get("config")).get("model")).get("model_name")
    builder = TrajectoryBuilder(Agent(name="mini_swe_agent",
                                      version=str(info.get("mini_version") or "unknown"),
                                      model_name=model if isinstance(model, str) else None))
    for message in data.get("messages") or []:
        if not isinstance(message, dict):
            continue
        role, text = message.get("role"), _text(message.get("content"))
        extra = as_dict(message.get("extra"))
        if role == "assistant":
            response = as_dict(extra.get("response"))
            builder.agent(message=text, reasoning=_text(message.get("reasoning_content")),
                          tool_calls=_tool_calls(message), metrics=_metrics(response.get("usage")),
                          model_name=response.get("model"), timestamp=_timestamp(extra))
        elif role == "tool":
            builder.tool_result(str(message.get("tool_call_id")), text)
        elif role == "user" and text.strip():
            builder.user(text)
        elif role in ("system", "exit") and text.strip():
            builder.system(text)
    return builder.build()


def _error(data: dict[str, Any]) -> ErrorInfo | None:
    """How the run ended, when that was not a submitted task: the exit status, or for an
    exception, its type, or else what its message says."""
    messages = [m for m in data.get("messages") or [] if isinstance(m, dict)]
    last = messages[-1] if messages and messages[-1].get("role") == "exit" else {}
    extra = as_dict(last.get("extra"))
    status = str(extra.get("exit_status") or "")
    if status in ("", "Submitted"):
        return None
    message = str(extra.get("exception_str") or last.get("content") or status)
    return ErrorInfo(kind=_EXIT_KINDS.get(status) or classify(message) or status,
                     message=message[-2000:])


class MiniSweAgent(Harness):
    name = "mini_swe_agent"
    tool = Package(exe="mini", requirement="mini-swe-agent=={version}",
                   with_requirements=(_LITELLM, "orjson", "fastapi"))
    default_version = "2.4.6"
    sessions = (_OUTPUT,)

    def env_vars(self, ctx: AgentContext) -> dict[str, str]:
        """Skip the first-run setup, and do not fail on models without a known price.
        Configured variables override these."""
        return {"MSWEA_CONFIGURED": "true", "MSWEA_COST_TRACKING": "ignore_errors",
                **super().env_vars(ctx)}

    async def inference_hosts(self, ctx: AgentContext) -> set[str]:
        """Also the API of the provider the model name picks, as LiteLLM picks it: by a prefix
        such as deepseek/, or for a bare name, Anthropic's for Claude and else OpenAI's. A
        bedrock/ model reaches its region's endpoint."""
        model = self.config.model or self._env.get("MSWEA_MODEL_NAME", "")
        if "/" in model:
            provider = model.split("/", 1)[0]
        else:
            provider = "anthropic" if model.startswith("claude") else "openai"
        hosts = {_PROVIDER_HOSTS[provider]} if model and provider in _PROVIDER_HOSTS else set()
        region = self._env.get("AWS_REGION_NAME") or self._env.get("AWS_REGION")
        if provider == "bedrock" and region:
            hosts.add(f"bedrock-runtime.{region}.amazonaws.com")
        return hosts | await super().inference_hosts(ctx)

    def command(self, ctx: AgentContext) -> AgentCommand:
        """The task goes as an argument: mini reads no stdin. Its default cost limit is off,
        as Bench sets no budget."""
        argv = [ctx.executable or "mini", "--yolo", "--exit-immediately", "--cost-limit", "0",
                "--output", f"{ctx.home.rstrip('/')}/{_OUTPUT}", "--task", ctx.task.instruction]
        if self.config.model:
            argv += ["--model", self.config.model]
        return AgentCommand([*argv, *self.config.args])

    def parse(self, agent_dir: Path) -> AgentOutput:
        data = _load(agent_dir / "sessions" / _OUTPUT)
        if data is None:
            return AgentOutput(trajectory=None)
        return AgentOutput(trajectory=to_trajectory(data), error=_error(data))
