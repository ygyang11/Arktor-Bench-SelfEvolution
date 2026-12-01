from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import certifi
import pytest
from support import agent_context

from arktor_bench.config import HarnessInvocation
from arktor_bench.datasets.task_dir import load_task
from arktor_bench.environment.container import Container
from arktor_bench.harness import codex
from arktor_bench.harness.base import AgentContext
from arktor_bench.harness.codex import Codex, to_trajectory
from arktor_bench.harness.toolchain import Bundle, Release
from arktor_bench.trajectory.atif import SubagentTrajectoryRef, ToolCall
from arktor_bench.trajectory.builder import usage

FIXTURES = Path(__file__).parent / "fixtures" / "codex"
TASK = Path(__file__).parents[1] / "fixtures" / "packs" / "general" / "T001_min"


def _write_stream(agent_dir: Path, *events: dict[str, Any]) -> None:
    (agent_dir / "stdout.txt").write_text("".join(json.dumps(e) + "\n" for e in events))


def test_the_rollouts_become_a_trajectory() -> None:
    trajectory = to_trajectory(FIXTURES / "sessions")
    assert trajectory is not None
    assert (trajectory.agent.name, trajectory.agent.version, trajectory.agent.model_name,
            trajectory.session_id) == ("codex", "0.171.0", "gpt-6.2-sol", "r1")
    assert trajectory.agent.tool_definitions == [                  # as the thread was given them
        {"type": "namespace", "name": "functions", "description": "Built-in tools.",
         "tools": [{"type": "function", "name": "exec_command", "description": "Run a command.",
                    "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}}]}]
    assert [(step.source, step.message) for step in trajectory.steps] == [
        ("system", "You may run commands."),                       # a developer message
        ("user", "Fix the bug in app.py"),
        ("agent", ""),
        ("agent", ""),
        ("user", "Also keep the style."),                          # waited for its call to end
        ("system", "Summary: app.py divides by zero."),
        ("agent", "Fixed."),
        ("agent", ""),                                             # interrupted: no output
    ]                                  # the repeated token count and the cut-off line are skipped
    first, spawn, _, _, last, interrupted = trajectory.steps[2:]
    assert first.reasoning_content == "Look first."
    assert first.tool_calls == [ToolCall(tool_call_id="c1", function_name="exec_command",
                                         arguments={"cmd": "cat app.py"})]
    assert first.metrics == usage(prompt=1000, completion=50, cached=200, reasoning=10)
    assert first.observation is not None                           # returned before its step
    assert [(r.source_call_id, r.content) for r in first.observation.results] == [
        ("c1", "print(1/0)")]
    assert spawn.observation is not None
    assert spawn.observation.results[0].subagent_trajectory_ref == [
        SubagentTrajectoryRef(trajectory_id="k1")]
    assert trajectory.steps[5].extra == {"compaction": {}}
    assert last.tool_calls == [ToolCall(tool_call_id="c3", function_name="apply_patch",
                                        arguments={"input": "*** Begin Patch"})]
    assert last.observation is not None and last.observation.results[0].content == (
        "Done\n\n[image]")
    assert last.metrics == usage(prompt=2000, completion=45, cached=1800, reasoning=5)
    assert interrupted.metrics == usage(prompt=2100, completion=0, cached=0, reasoning=0)
    assert trajectory.subagent_trajectories is not None
    tester, lost = trajectory.subagent_trajectories    # the second has no recorded result
    assert (tester.trajectory_id, tester.agent.model_name, tester.agent.tool_definitions,
            len(tester.steps)) == ("k1", "gpt-6.2-sol-mini", None, 2)
    assert lost.trajectory_id == "k2"
    final = trajectory.final_metrics
    assert final is not None
    assert (final.total_prompt_tokens, final.total_completion_tokens, final.total_cached_tokens,
            final.total_steps) == (7700, 155, 3000, 8)
    assert final.extra == {"reasoning_output_tokens": 15, "max_prompt_tokens": 2100}


def test_the_main_thread_is_chosen_by_id(tmp_path: Path) -> None:
    sessions = tmp_path / "sessions"
    shutil.copytree(FIXTURES / "sessions", sessions)
    other = [{"type": "session_meta", "payload": {"id": "r2", "source": "exec"}},
             {"type": "response_item", "payload": {"type": "message", "role": "user",
                                                   "content": "another run"}}]
    (sessions / "rollout-r2.jsonl").write_text("".join(json.dumps(r) + "\n" for r in other))
    assert to_trajectory(sessions) is None                             # two main threads
    chosen = to_trajectory(sessions, "r2")
    assert chosen is not None and chosen.steps[0].message == "another run"
    assert to_trajectory(tmp_path / "missing") is None


def test_parse_reads_the_rollouts_and_the_stream(tmp_path: Path) -> None:
    shutil.copytree(FIXTURES / "sessions", tmp_path / "sessions" / ".codex" / "sessions")
    _write_stream(tmp_path, {"type": "thread.started", "thread_id": "r1"},
                  {"type": "turn.completed", "usage": {}})
    output = Codex(HarnessInvocation()).parse(tmp_path)
    assert output.error is None
    assert output.trajectory is not None and output.trajectory.session_id == "r1"


@pytest.mark.parametrize(("events", "kind"), [
    ([{"type": "turn.completed"}], None),
    ([{"type": "turn.failed", "error": {"message": "unexpected status 401 Unauthorized"}}],
     "auth_failed"),
    ([{"type": "error", "message": "exceeded retry limit: 429 Too Many Requests"}],
     "rate_limited"),
    ([{"type": "error", "message": "reconnecting, 429 Too Many Requests"},
      {"type": "turn.completed"}], None),                              # recovered
    ([{"type": "turn.failed", "error": {"message": "odd"}}], "harness_error"),
    ([], None),
])
def test_the_error_is_what_the_run_reported(tmp_path: Path, events: list[dict[str, Any]],
                                            kind: str | None) -> None:
    _write_stream(tmp_path, *events)
    error = Codex(HarnessInvocation()).parse(tmp_path).error
    assert (error.kind if error else None) == kind


def test_command() -> None:
    harness = Codex(HarnessInvocation(model="gpt-6.2-sol",
                                      args=["-c", "model_reasoning_effort=high"]))
    ctx = AgentContext(container=Container("c", "/app", "root"), task=load_task(TASK),
                       user="root", home="/root", workdir="/app", executable="/opt/codex")
    command = harness.command(ctx)
    assert command.argv == ["/opt/codex", "exec", "--json",
                            "--dangerously-bypass-approvals-and-sandbox", "--skip-git-repo-check",
                            "--model", "gpt-6.2-sol", "-c", "model_reasoning_effort=high"]
    assert command.stdin == ctx.task.instruction


def test_the_release_comes_with_its_published_digest(monkeypatch: pytest.MonkeyPatch,
                                                     tmp_path: Path) -> None:
    assets = [{"name": f"{name}-aarch64-unknown-linux-musl.tar.gz",
               "browser_download_url": f"https://example.test/{name}.tar.gz",
               "digest": "sha256:" + "ab" * 32} for name in ("codex", "codex-package")]
    (tmp_path / "0.171.0.json").write_text(json.dumps({"assets": assets}))
    monkeypatch.setattr(codex, "_RELEASE", tmp_path.as_uri() + "/{version}.json")
    assert isinstance(Codex.tool, Bundle)                 # with codex-code-mode-host and the rest
    assert Codex.tool.release("0.171.0", "arm64") == Release(
        url="https://example.test/codex-package.tar.gz", sha256="ab" * 32)


async def test_inference_hosts_add_each_model_provider() -> None:
    config = ('model_provider = "relay"\n[model_providers.relay]\n'
              'base_url = "https://relay.example.com/v1"\n'
              '[model_providers.local]\nbase_url = "http://10.0.0.5:8000/v1"\n')
    openai = {"api.openai.com", "chatgpt.com", "auth.openai.com"}
    harness = Codex(HarnessInvocation())
    assert await harness.inference_hosts(agent_context({"/root/.codex/config.toml": config})) == (
        openai | {"relay.example.com", "10.0.0.5"})
    moved = Codex(HarnessInvocation(env_vars={"CODEX_HOME": "/cfg"}))
    assert "relay.example.com" in await moved.inference_hosts(
        agent_context({"/cfg/config.toml": config}))
    assert await harness.inference_hosts(
        agent_context({"/root/.codex/config.toml": "not = [toml"})) == openai


def test_its_own_requests_trust_a_mounted_ca_bundle() -> None:
    ctx = agent_context()
    harness = Codex(HarnessInvocation())
    ca = harness.env_vars(ctx)["CODEX_CA_CERTIFICATE"]
    assert harness.mounts() == {ca: Path(certifi.where())}
    configured = Codex(HarnessInvocation(env_vars={"CODEX_CA_CERTIFICATE": "/etc/corp.pem"}))
    assert configured.env_vars(ctx)["CODEX_CA_CERTIFICATE"] == "/etc/corp.pem"
