from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from support import agent_context

from arktor_bench.config import HarnessInvocation
from arktor_bench.datasets.task_dir import load_task
from arktor_bench.environment.container import Container
from arktor_bench.harness import claude_code
from arktor_bench.harness.base import AgentContext
from arktor_bench.harness.claude_code import ClaudeCode, to_trajectory
from arktor_bench.harness.toolchain import Binary, Release
from arktor_bench.trajectory.atif import SubagentTrajectoryRef, ToolCall
from arktor_bench.trajectory.builder import usage

FIXTURES = Path(__file__).parent / "fixtures" / "claude_code"
TASK = Path(__file__).parents[1] / "fixtures" / "packs" / "general" / "T001_min"


def _write_stream(agent_dir: Path, *events: dict[str, Any]) -> None:
    (agent_dir / "stdout.txt").write_text("".join(json.dumps(e) + "\n" for e in events))


def test_the_session_becomes_a_trajectory() -> None:
    trajectory = to_trajectory(FIXTURES / "projects")
    assert trajectory is not None
    assert (trajectory.agent.name, trajectory.agent.version, trajectory.agent.model_name,
            trajectory.session_id) == ("claude_code", "2.1.331", "claude-opus-5-5", "s1")
    assert [(step.source, step.message) for step in trajectory.steps] == [
        ("user", "Fix the bug in app.py"),
        ("agent", ""),
        ("system", "Summary: app.py divides by zero; the tests are in tests/."),
        ("agent", "Checking with the test agent."),
        ("system", "API Error: 500 Internal server error"),           # written by the CLI
        ("agent", "Fixed the division."),
    ]                                  # the duplicate event and the cut-off last line are skipped
    first = trajectory.steps[1]        # one response written as three events
    assert first.reasoning_content == "Read the file, and ask for the tests."
    assert first.tool_calls == [
        ToolCall(tool_call_id="t1", function_name="Bash", arguments={"command": "cat app.py"}),
        ToolCall(tool_call_id="t2", function_name="Agent", arguments={"prompt": "Find the tests"}),
    ]
    assert first.metrics == usage(prompt=2010, completion=60, cached=0, reasoning=12)   # the last
    assert first.observation is not None
    assert [(r.source_call_id, r.content) for r in first.observation.results] == [
        ("t1", "print(1/0)"), ("t2", "Tests are in tests/\n\n[image]")]
    assert trajectory.steps[2].extra == {"compaction": {"trigger": "auto", "pre_tokens": 150000}}
    resumed = trajectory.steps[3]
    assert resumed.tool_calls is not None and resumed.observation is not None
    assert resumed.tool_calls[0].arguments == {"input": "Which test covers app.py?"}
    ref = [SubagentTrajectoryRef(trajectory_id="a1")]
    assert first.observation.results[1].subagent_trajectory_ref == ref
    assert resumed.observation.results[0].subagent_trajectory_ref == ref
    assert trajectory.subagent_trajectories is not None
    (sub,) = trajectory.subagent_trajectories                         # embedded once
    assert (sub.trajectory_id, sub.agent.model_name, len(sub.steps)) == (
        "a1", "claude-haiku-5-5", 4)
    final = trajectory.final_metrics
    assert final is not None
    assert (final.total_prompt_tokens, final.total_completion_tokens, final.total_cached_tokens,
            final.total_steps) == (9820, 135, 6100, 6)
    assert final.extra == {"reasoning_output_tokens": 12, "max_prompt_tokens": 3105}


def test_the_session_is_chosen_by_id(tmp_path: Path) -> None:
    projects = tmp_path / "projects"
    shutil.copytree(FIXTURES / "projects", projects)
    other = {"type": "user", "uuid": "o1", "message": {"role": "user", "content": "another run"}}
    (projects / "-app" / "s2.jsonl").write_text(json.dumps(other) + "\n")
    assert to_trajectory(projects) is None                            # two sessions, no id
    chosen = to_trajectory(projects, "s2")
    assert chosen is not None and chosen.steps[0].message == "another run"
    assert to_trajectory(tmp_path / "missing") is None


def test_a_subagent_that_returned_nothing_is_embedded_too(tmp_path: Path) -> None:
    projects = tmp_path / "projects"
    shutil.copytree(FIXTURES / "projects", projects)
    subagents = projects / "-app" / "s1" / "subagents"
    shutil.copy(subagents / "agent-a1.jsonl", subagents / "agent-a2.jsonl")   # no result came
    trajectory = to_trajectory(projects)
    assert trajectory is not None and trajectory.subagent_trajectories is not None
    linked, lost = trajectory.subagent_trajectories
    assert (linked.trajectory_id, lost.trajectory_id) == ("a1", "a2")
    final, lost_final = trajectory.final_metrics, lost.final_metrics
    assert final is not None and lost_final is not None and lost_final.total_prompt_tokens
    assert final.total_prompt_tokens == 9820 + lost_final.total_prompt_tokens       # counted too


def test_parse_reads_the_sessions_and_the_stream(tmp_path: Path) -> None:
    shutil.copytree(FIXTURES / "projects", tmp_path / "sessions" / ".claude" / "projects")
    _write_stream(tmp_path, {"type": "system", "subtype": "init", "session_id": "s1"},
                  {"type": "result", "subtype": "success", "is_error": False, "result": "Fixed."})
    output = ClaudeCode(HarnessInvocation()).parse(tmp_path)
    assert output.error is None
    assert output.trajectory is not None and output.trajectory.session_id == "s1"


@pytest.mark.parametrize(("events", "kind"), [
    ([{"type": "result", "subtype": "success", "is_error": False, "result": "Done"}], None),
    ([{"type": "result", "subtype": "success", "is_error": True,
       "result": "API Error: Overloaded"}], "overloaded"),
    ([{"type": "result", "subtype": "success", "is_error": True,
       "result": "Invalid API key · Please run /login"}], "auth_failed"),
    ([{"type": "result", "subtype": "error_max_turns", "is_error": True}], "max_turns"),
    ([{"type": "result", "subtype": "error_during_execution", "is_error": True}],
     "error_during_execution"),
    ([{"type": "result", "subtype": "success", "is_error": True, "result": "odd"}],
     "harness_error"),
    ([{"type": "error", "error": {"message": "rate limit exceeded"}}], "rate_limited"),
    ([{"type": "assistant", "message": {"content": "API Error: Overloaded"}}], None),   # model text
    ([], None),
])
def test_the_error_is_what_the_run_reported(tmp_path: Path, events: list[dict[str, Any]],
                                            kind: str | None) -> None:
    _write_stream(tmp_path, *events)
    error = ClaudeCode(HarnessInvocation()).parse(tmp_path).error
    assert (error.kind if error else None) == kind


def test_command_and_env() -> None:
    harness = ClaudeCode(HarnessInvocation(model="claude-opus-5-5", args=["--max-turns", "50"],
                                           env_vars={"IS_SANDBOX": "0"}))
    ctx = AgentContext(container=Container("c", "/app", "root"), task=load_task(TASK),
                       user="root", home="/root", workdir="/app", executable="/opt/claude")
    command = harness.command(ctx)
    assert command.argv == ["/opt/claude", "--print", "--verbose", "--output-format",
                            "stream-json", "--dangerously-skip-permissions",
                            "--model", "claude-opus-5-5", "--max-turns", "50"]
    assert command.stdin == ctx.task.instruction
    assert harness.env_vars(ctx) == {"IS_SANDBOX": "0",                  # configured ones win
                                     "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"}


def test_the_release_is_checked_against_its_manifest(monkeypatch: pytest.MonkeyPatch,
                                                     tmp_path: Path) -> None:
    (tmp_path / "2.1.331").mkdir()
    (tmp_path / "2.1.331" / "manifest.json").write_text(
        json.dumps({"platforms": {"linux-arm64": {"checksum": "ab" * 32}}}))
    monkeypatch.setattr(claude_code, "_RELEASES", tmp_path.as_uri())
    assert isinstance(ClaudeCode.tool, Binary)
    assert ClaudeCode.tool.release("2.1.331", "arm64") == Release(
        url=f"{tmp_path.as_uri()}/2.1.331/linux-arm64/claude", sha256="ab" * 32)


async def test_inference_hosts_follow_settings_and_bedrock() -> None:
    settings = json.dumps({"env": {"ANTHROPIC_BASE_URL": "https://relay.example.com/api",
                                   "CLAUDE_CODE_USE_BEDROCK": "1", "AWS_REGION": "us-west-2"}})
    harness = ClaudeCode(HarnessInvocation(env_vars={"OTHER_URL": "https://other.example.com"}))
    hosts = await harness.inference_hosts(agent_context({"/root/.claude/settings.json": settings}))
    assert hosts == {"api.anthropic.com", "relay.example.com", "other.example.com",
                     "bedrock-runtime.us-west-2.amazonaws.com"}
    moved = ClaudeCode(HarnessInvocation(env_vars={"CLAUDE_CONFIG_DIR": "/cfg"}))
    assert "relay.example.com" in await moved.inference_hosts(
        agent_context({"/cfg/settings.json": settings}))
    assert await ClaudeCode(HarnessInvocation()).inference_hosts(
        agent_context({"/root/.claude/settings.json": "{not json"})) == {"api.anthropic.com"}
