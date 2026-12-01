from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from arktor_bench.trajectory.atif import Agent, ToolCall, Trajectory
from arktor_bench.trajectory.builder import TrajectoryBuilder, usage
from arktor_bench.trajectory.outline import outline

AGENT = Agent(name="arktor", version="1.0", model_name="m")


def _sub(trajectory_id: str) -> Trajectory:
    child = TrajectoryBuilder(AGENT, trajectory_id=trajectory_id)
    child.user("find the callers")
    child.agent(message="two callers", metrics=usage(prompt=10, completion=2))
    sub = child.build()
    assert sub is not None
    return sub


def _trajectory() -> Trajectory:
    builder = TrajectoryBuilder(AGENT)
    builder.system("You are a coding agent.")
    builder.user("Fix the bug.\n" + "x" * 300)
    builder.agent(tool_calls=[ToolCall(tool_call_id="c1", function_name="grep",
                                       arguments={"pattern": "def parse", "path": "src/"}),
                              ToolCall(tool_call_id="c0", function_name="plan",
                                       arguments={"steps": [{"step": "read"}]})])
    builder.tool_result("c1", "src/a.py:1: def parse(")
    builder.agent(tool_calls=[ToolCall(tool_call_id="c2", function_name="sub_agent",
                                       arguments={"task": "find the callers"})])
    builder.tool_result("c2", "two callers", subagent=_sub("sub.1"))
    builder.compaction("summary so far", pre_tokens=1000)
    builder.subagent(_sub("sub.2"))                       # never returned
    builder.agent(message="Done.\u2028")                   # a line break to splitlines, not to JSON
    trajectory = builder.build()
    assert trajectory is not None
    return trajectory


def _write(path: Path, trajectory: Trajectory) -> Path:
    path.write_text(trajectory.model_dump_json(indent=2, exclude_none=True) + "\n")
    return path


def test_each_step_has_a_line_with_the_lines_that_hold_it(tmp_path: Path) -> None:
    path = _write(tmp_path / "trajectory.json", _trajectory())
    text = outline(path, "runs/r/arktor/1: arktor, model m, trial, completed, reward 0.0")
    lines = text.splitlines()
    assert lines[0] == "runs/r/arktor/1: arktor, model m, trial, completed, reward 0.0"
    file_lines = path.read_text().split("\n")              # as an editor numbers them
    for line in lines[1:]:
        step_id, first, last = re.fullmatch(r" *(\S+) .* \[lines (\d+)-(\d+)\]", line).groups()
        step = json.loads("\n".join(file_lines[int(first) - 1:int(last)]).rstrip(","))
        assert step["step_id"] == int(step_id.rsplit(".", 1)[-1])


def test_steps_say_what_they_did(tmp_path: Path) -> None:
    text = outline(_write(tmp_path / "trajectory.json", _trajectory()), "t")
    lines = [re.sub(r" \[lines \d+-\d+\]$", "", line) for line in text.splitlines()[1:]]
    assert lines == [
        '1 system: "You are a coding agent." (23 chars)',
        f'2 user: "Fix the bug. {"x" * 84}..." (313 chars)',
        '3 agent: grep {"pattern": "def parse", "path": "src/"}; plan {"steps": [{"step": "read"}]}'
        ' -> 22 chars',
        '4 agent: sub_agent {"task": "find the callers"} -> 11 chars',
        '  4.1 user: "find the callers" (16 chars)',
        '  4.2 agent: "two callers" (11 chars)',
        "5 system: compaction (14 chars)",
        '6 agent: "Done." (6 chars)',
        '  sub.2.1 user: "find the callers" (16 chars)',
        '  sub.2.2 agent: "two callers" (11 chars)',
    ]


def test_a_file_written_otherwise_is_outlined_without_lines(tmp_path: Path) -> None:
    path = tmp_path / "trajectory.json"
    path.write_text(_trajectory().model_dump_json(exclude_none=True))
    lines = outline(path, "t").splitlines()
    assert len(lines) == 11 and not any("[lines" in line for line in lines)


def test_a_file_that_is_not_a_trajectory_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "trajectory.json"
    path.write_text('{"steps": []}')
    with pytest.raises(ValueError):
        outline(path, "t")
