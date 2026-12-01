from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from support import agent_context

from arktor_bench.config import HarnessInvocation
from arktor_bench.datasets.task_dir import load_task
from arktor_bench.environment.container import Container
from arktor_bench.harness.base import AgentContext
from arktor_bench.harness.mini_swe_agent import MiniSweAgent, to_trajectory
from arktor_bench.trajectory.atif import ToolCall
from arktor_bench.trajectory.builder import usage

FIXTURE = Path(__file__).parent / "fixtures" / "mini_swe_agent" / "mini.traj.json"
TASK = Path(__file__).parents[1] / "fixtures" / "packs" / "general" / "T001_min"


def test_the_saved_trajectory_becomes_a_trajectory() -> None:
    trajectory = to_trajectory(json.loads(FIXTURE.read_text()))
    assert trajectory is not None
    assert (trajectory.agent.name, trajectory.agent.version, trajectory.agent.model_name) == (
        "mini_swe_agent", "2.4.6", "anthropic/claude-opus-5-5")
    assert [(step.source, step.message) for step in trajectory.steps] == [
        ("system", "You are a helpful assistant that can interact with a computer."),
        ("user", "Fix the bug in app.py"),
        ("agent", "Let me look."),
        ("agent", "Fixed; submitting."),
    ]                                  # the empty exit message of a submitted task is left out
    look = trajectory.steps[2]
    assert (look.reasoning_content, look.model_name, look.timestamp) == (
        "Check the file first.", "claude-opus-5-5", "2026-01-01T00:00:00+00:00")
    assert look.tool_calls == [ToolCall(tool_call_id="call_1", function_name="bash",
                                        arguments={"command": "cat app.py"})]
    assert look.metrics == usage(prompt=1200, completion=40, cached=800, reasoning=12)
    assert look.observation is not None
    assert look.observation.results[0].content == '{"returncode": 0, "output": "print(1/0)"}'
    final = trajectory.final_metrics
    assert final is not None
    assert (final.total_prompt_tokens, final.total_completion_tokens, final.total_cached_tokens,
            final.total_steps) == (2700, 70, 2000, 4)


def _ended(status: str, content: str = "", exception: str = "") -> dict[str, Any]:
    extra = {"exit_status": status, **({"exception_str": exception} if exception else {})}
    return {"messages": [{"role": "user", "content": "task"},
                         {"role": "exit", "content": content, "extra": extra}]}


@pytest.mark.parametrize(("data", "kind"), [
    (_ended("Submitted"), None),
    (_ended("LimitsExceeded", "LimitsExceeded"), "max_turns"),
    (_ended("AuthenticationError", exception="litellm.AuthenticationError: bad key"),
     "auth_failed"),
    (_ended("BadRequestError", exception="litellm.BadRequestError: prompt is too long: "
                                         "210000 tokens > 200000 maximum"), "context_exceeded"),
    (_ended("RepeatedFormatError", "RepeatedFormatError"), "RepeatedFormatError"),
    ({"messages": [{"role": "user", "content": "task"}]}, None),       # killed: no exit message
])
def test_the_error_is_how_the_run_ended(tmp_path: Path, data: dict[str, Any],
                                        kind: str | None) -> None:
    saved = tmp_path / "sessions" / ".arktor-bench" / "mini.traj.json"
    saved.parent.mkdir(parents=True)
    saved.write_text(json.dumps(data))
    error = MiniSweAgent(HarnessInvocation()).parse(tmp_path).error
    assert (error.kind if error else None) == kind


def test_parse_without_a_saved_trajectory(tmp_path: Path) -> None:
    output = MiniSweAgent(HarnessInvocation()).parse(tmp_path)
    assert (output.trajectory, output.error) == (None, None)


def test_command_and_env() -> None:
    harness = MiniSweAgent(HarnessInvocation(model="anthropic/claude-opus-5-5",
                                             args=["--cost-limit", "5"],
                                             env_vars={"MSWEA_COST_TRACKING": "default"}))
    ctx = AgentContext(container=Container("c", "/app", "root"), task=load_task(TASK),
                       user="root", home="/root/", workdir="/app", executable="/opt/mini")
    command = harness.command(ctx)
    assert command.argv == ["/opt/mini", "--yolo", "--exit-immediately", "--cost-limit", "0",
                            "--output", "/root/.arktor-bench/mini.traj.json",
                            "--task", ctx.task.instruction, "--model", "anthropic/claude-opus-5-5",
                            "--cost-limit", "5"]              # a later --cost-limit wins
    assert command.stdin is None
    assert harness.env_vars(ctx) == {"MSWEA_CONFIGURED": "true",
                                     "MSWEA_COST_TRACKING": "default"}   # configured ones win


@pytest.mark.parametrize(("model", "env_vars", "hosts"), [
    ("deepseek/deepseek-chat", {}, {"api.deepseek.com"}),
    ("openrouter/moonshotai/kimi-k3", {}, {"openrouter.ai"}),
    ("gpt-6.2-sol", {}, {"api.openai.com"}),
    ("claude-opus-5-5", {}, {"api.anthropic.com"}),
    ("bedrock/anthropic.claude-opus-5-5", {"AWS_REGION_NAME": "eu-west-1"},
     {"bedrock-runtime.eu-west-1.amazonaws.com"}),
    ("openai/gpt-6.2-sol", {"OPENAI_BASE_URL": "https://relay.example.com/v1"},
     {"api.openai.com", "relay.example.com"}),
    ("custom/model", {}, set()),
    ("", {}, set()),
])
async def test_inference_hosts_follow_the_provider_the_model_picks(
        model: str, env_vars: dict[str, str], hosts: set[str]) -> None:
    harness = MiniSweAgent(HarnessInvocation(model=model, env_vars=env_vars))
    assert await harness.inference_hosts(agent_context()) == hosts
