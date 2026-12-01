from __future__ import annotations

import pytest

from arktor_bench.trajectory.atif import (
    Agent,
    ObservationResult,
    SubagentTrajectoryRef,
    ToolCall,
    Trajectory,
)
from arktor_bench.trajectory.builder import TrajectoryBuilder, tool_call, usage

AGENT = Agent(name="x", version="1.0", model_name="m")


def _call(call_id: str) -> ToolCall:
    return ToolCall(tool_call_id=call_id, function_name="bash", arguments={"cmd": call_id})


def _results(trajectory: Trajectory, step_id: int) -> list[tuple[str | None, str | None]]:
    observation = trajectory.steps[step_id - 1].observation
    assert observation is not None
    return [(r.source_call_id, r.content) for r in observation.results]


def _observed(trajectory: Trajectory) -> list[ObservationResult]:
    return [result for step in trajectory.steps if step.observation
            for result in step.observation.results]


def test_tool_results_go_on_the_step_that_made_the_call() -> None:
    builder = TrajectoryBuilder(AGENT, session_id="s")
    builder.user("do it", timestamp="2026-01-01T00:00:00Z")
    builder.agent(reasoning="plan", tool_calls=[_call("a"), _call("b")],
                  metrics=usage(prompt=100, completion=10, cached=80, reasoning=4))
    builder.agent(message="next", tool_calls=[_call("c")], metrics=usage(prompt=150, completion=5))
    for call_id in ("a", "c", "b", "unknown"):
        builder.tool_result(call_id, f"out {call_id}")
    trajectory = builder.build()
    assert trajectory is not None
    assert [step.step_id for step in trajectory.steps] == [1, 2, 3]
    assert _results(trajectory, 2) == [("a", "out a"), ("b", "out b")]
    assert _results(trajectory, 3) == [("c", "out c"), (None, "out unknown")]
    final = trajectory.final_metrics
    assert final is not None
    assert (final.total_prompt_tokens, final.total_completion_tokens, final.total_cached_tokens,
            final.total_cost_usd, final.total_steps) == (250, 15, 80, None, 3)
    assert final.extra == {"reasoning_output_tokens": 4, "max_prompt_tokens": 150}


def test_subagents_are_embedded_and_counted() -> None:
    child = TrajectoryBuilder(AGENT, trajectory_id="sub-1")
    child.user("look around")
    child.agent(message="found it", metrics=usage(prompt=1000, completion=50, reasoning=7))
    sub = child.build()
    builder = TrajectoryBuilder(AGENT)
    builder.user("do it")
    builder.agent(tool_calls=[_call("spawn")], metrics=usage(prompt=200, completion=20))
    builder.tool_result("spawn", "found it", subagent=sub)
    builder.compaction("so far: found it", trigger="auto", pre_tokens=180000)
    builder.compaction("so far, again")                          # nothing known about it
    builder.system("API Error: Overloaded")
    trajectory = builder.build()
    assert trajectory is not None and trajectory.subagent_trajectories == [sub]
    observation = trajectory.steps[1].observation
    assert observation is not None and observation.results[0].subagent_trajectory_ref is not None
    assert observation.results[0].subagent_trajectory_ref[0].trajectory_id == "sub-1"
    compaction = trajectory.steps[2]
    assert (compaction.source, compaction.message) == ("system", "so far: found it")
    assert compaction.extra == {"compaction": {"trigger": "auto", "pre_tokens": 180000}}
    assert trajectory.steps[3].extra == {"compaction": {}}
    assert (trajectory.steps[4].source, trajectory.steps[4].extra) == ("system", None)
    final = trajectory.final_metrics
    assert final is not None
    assert (final.total_prompt_tokens, final.total_completion_tokens) == (1200, 70)
    assert final.extra == {"reasoning_output_tokens": 7, "max_prompt_tokens": 200}  # own prompts
    text = trajectory.model_dump_json(exclude_none=True)
    assert '"schema_version":"ATIF-v1.7"' in text and "null" not in text


def test_a_subagent_is_embedded_once_and_needs_its_own_id() -> None:
    child = TrajectoryBuilder(AGENT, trajectory_id="sub-1")
    child.user("x")
    sub = child.build()
    builder = TrajectoryBuilder(AGENT)
    builder.agent(tool_calls=[_call("a"), _call("b"), _call("c")])
    builder.tool_result("a", "first", subagent=sub)
    builder.tool_result("b", "resumed", subagent=sub)                  # the same subagent again
    trajectory = builder.build()
    assert trajectory is not None and trajectory.subagent_trajectories == [sub]
    assert [r.subagent_trajectory_ref for r in _observed(trajectory)] == [
        [SubagentTrajectoryRef(trajectory_id="sub-1")]] * 2
    with pytest.raises(ValueError, match="another subagent trajectory has"):
        builder.tool_result("c", "", subagent=child.build())           # a different one, same id
    unnamed = TrajectoryBuilder(AGENT)
    unnamed.user("x")
    with pytest.raises(ValueError, match="needs a trajectory_id"):
        builder.tool_result("c", "", subagent=unnamed.build())


def test_no_steps_builds_nothing() -> None:
    builder = TrajectoryBuilder(AGENT)
    builder.tool_result("a", "no agent step to attach to")
    assert builder.build() is None


def test_tool_call_arguments_are_an_object() -> None:
    assert tool_call("a", "bash", {"cmd": "ls"}).arguments == {"cmd": "ls"}
    patch = tool_call("b", "apply_patch", "*** Begin Patch")      # a custom tool's free text
    assert patch.arguments == {"input": "*** Begin Patch"}
