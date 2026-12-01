from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from support import agent_context

from arktor_bench.config import HarnessInvocation
from arktor_bench.datasets.task_dir import load_task
from arktor_bench.environment.container import Container
from arktor_bench.harness.arktor import Arktor, to_trajectory
from arktor_bench.harness.base import AgentContext
from arktor_bench.trajectory.atif import SubagentTrajectoryRef
from arktor_bench.trajectory.builder import usage

RECORD = Path(__file__).parent / "fixtures" / "arktor" / "record.jsonl"
TASK = Path(__file__).parents[1] / "fixtures" / "packs" / "general" / "T001_min"


def test_the_record_becomes_a_trajectory() -> None:
    trajectory = to_trajectory(RECORD, "0.6.0")
    assert trajectory is not None
    assert (trajectory.agent.name, trajectory.agent.version, trajectory.agent.model_name) == (
        "arktor", "0.6.0", "gpt-6.2-sol")
    assert trajectory.agent.tool_definitions == [            # those of its first call
        {"name": "read_file", "description": "Read a file.",
         "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}]
    assert [(step.source, step.message.split("\n")[0]) for step in trajectory.steps] == [
        ("system", "You are arktor."),           # once: a later request's system messages are not
        ("user", "[Goal] Begin working toward the persistent objective below."),
        ("agent", "Starting."),
        ("system", "Summary: app.py divides by zero; tests in tests/."),
        ("agent", "Fixed."),
        ("system", "<status>incomplete</status>"),
        ("user", "[Goal continuation] Run the tests."),          # new in its request
        ("agent", "Tests pass."),
    ]                                  # the cut-off last line is skipped
    start = trajectory.steps[2]
    assert start.metrics == usage(prompt=13000, completion=50, cached=12000, reasoning=10)
    assert start.observation is not None
    assert [(r.source_call_id, r.subagent_trajectory_ref) for r in start.observation.results] == [
        ("t2", None), ("t1", [SubagentTrajectoryRef(trajectory_id="cli.sub.research.1")])]
    compaction, evaluation = trajectory.steps[3], trajectory.steps[5]
    assert compaction.extra == {"compaction": {"pre_tokens": 15000},
                                "metrics": {"prompt_tokens": 15000, "completion_tokens": 300,
                                            "cached_tokens": 0}}
    assert evaluation.extra is not None
    assert evaluation.extra["goal_eval"] == {"status": "incomplete"}
    assert trajectory.subagent_trajectories is not None
    research, general = trajectory.subagent_trajectories     # general: no sub_agent call for it
    assert (research.trajectory_id, research.agent.model_name, research.agent.tool_definitions,
            [step.source for step in research.steps]) == (
        "cli.sub.research.1", "gpt-6.2-sol-mini", None, ["system", "user", "agent"])
    assert general.trajectory_id == "cli.sub.general.1"
    final = trajectory.final_metrics
    assert final is not None                 # the compaction and the evaluation count too
    assert (final.total_prompt_tokens, final.total_completion_tokens, final.total_cached_tokens,
            final.total_steps) == (48000, 545, 21500, 8)
    assert final.extra == {"reasoning_output_tokens": 70, "max_prompt_tokens": 13000}


def test_no_record_is_no_trajectory(tmp_path: Path) -> None:
    assert to_trajectory(tmp_path / "missing.jsonl", "0.6.0") is None


@pytest.mark.parametrize(("events", "kind"), [
    ([{"type": "step", "index": 0}, {"type": "result", "is_error": False, "output": "ok"}], None),
    ([{"type": "result", "is_error": True, "error": "Error code: 401 - invalid_api_key"}],
     "auth_failed"),
    ([{"type": "result", "is_error": True, "error": "boom"}], "harness_error"),
    ([{"type": "step", "index": 0}], None),                     # killed: no result
])
def test_the_error_is_what_the_run_reported(tmp_path: Path, events: list[dict[str, Any]],
                                            kind: str | None) -> None:
    (tmp_path / "stdout.txt").write_text("".join(json.dumps(e) + "\n" for e in events))
    error = Arktor(HarnessInvocation()).parse(tmp_path).error
    assert (error.kind if error else None) == kind


def test_command_and_env() -> None:
    harness = Arktor(HarnessInvocation(model="gpt-6.2-sol", args=["--max-steps", "80"]))
    ctx = AgentContext(container=Container("c", "/app", "root"), task=load_task(TASK),
                       user="root", home="/root", workdir="/app", executable="/opt/arktor")
    assert harness.command(ctx).argv == [
        "/opt/arktor", "-p", ctx.task.instruction, "--output-format", "json",
        "--record-file", "/root/.arktor-bench/arktor.record.jsonl", "--max-steps", "80"]
    assert harness.env_vars(ctx) == {"ARKTOR_LLM_MODEL": "gpt-6.2-sol"}
    assert Arktor(HarnessInvocation()).env_vars(ctx) == {}         # arktor.yaml decides


async def test_inference_hosts_read_the_arktor_yaml_arktor_reads() -> None:
    home = "llm:\n  base_url: https://home.example.com/v1\n"
    work = "llm:\n  base_url: https://work.example.com/v1\n"
    providers = {"api.openai.com", "api.anthropic.com", "openaipublic.blob.core.windows.net"}
    harness = Arktor(HarnessInvocation())
    assert await harness.inference_hosts(
        agent_context({"/root/.arktor/arktor.yaml": home})) == providers | {"home.example.com"}
    both = agent_context({"/root/.arktor/arktor.yaml": home, "/app/arktor.yaml": work})
    assert await harness.inference_hosts(both) == providers | {"work.example.com"}
    named = Arktor(HarnessInvocation(env_vars={"ARKTOR_CONFIG": "/cfg/a.yaml"}))
    named_ctx = agent_context({"/cfg/a.yaml": work, "/root/.arktor/arktor.yaml": home})
    assert await named.inference_hosts(named_ctx) == providers | {"work.example.com"}
    assert await harness.inference_hosts(
        agent_context({"/root/.arktor/arktor.yaml": "llm: [unclosed"})) == providers
