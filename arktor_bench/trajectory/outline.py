"""A trajectory file's outline: a line per step, with the lines of the file that hold it, so a
reader opens only the steps it needs."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path

from arktor_bench.trajectory.atif import COMPACTION, Step, Trajectory

_WIDTH = 100                                   # characters shown of a message or of arguments
_ARRAY = re.compile(r'( *)"(\w+)": \[')        # a line that opens an array, in an indented file

Spans = dict[int, tuple[int, int]]             # id() of a step -> its first and last line


def outline(path: Path, title: str) -> str:
    """title, then a line per step of the trajectory at path: its id and source, what it called
    or said, how long its output is, and the file lines it spans. A subagent's steps follow
    the call that started it, indented; a compaction is marked. Raises ValueError if the file
    does not hold a trajectory."""
    text = path.read_text()
    trajectory = Trajectory.model_validate_json(text)
    steps = list(_in_file_order(trajectory))
    found = list(_step_lines(text))
    spans = {id(step): span for step, span in zip(steps, found)} if len(found) == len(steps) else {}
    lines = [title]
    _render(trajectory, "", "", spans, lines)
    return "\n".join(lines) + "\n"


def _in_file_order(trajectory: Trajectory) -> Iterator[Step]:
    """The steps in the order they are written: a trajectory's own, then each subagent's."""
    yield from trajectory.steps
    for sub in trajectory.subagent_trajectories or []:
        yield from _in_file_order(sub)


def _step_lines(text: str) -> Iterator[tuple[int, int]]:
    """The first and last line, from 1, of each step in text, in the order they are written.
    text is a trajectory written with an indent of 2: each step object starts and ends on a line
    of its own, at the indent of the items of a trajectory's "steps" array. A "steps" array
    elsewhere, such as in a tool call's arguments, is not one."""
    arrays: list[tuple[str, str, bool]] = []   # the open arrays: key, its indent, a trajectory's
    start = 0
    for number, line in enumerate(text.split("\n"), 1):   # U+2028 is no line break here
        opened = _ARRAY.fullmatch(line)
        if opened is not None:
            key, indent = opened[2], opened[1]
            outer = arrays[-1] if arrays else None
            steps = key == "steps" and (indent == "  " if outer is None else
                                        outer[0] == "subagent_trajectories"
                                        and indent == outer[1] + "    ")
            arrays.append((key, indent, steps))
        elif arrays and line.rstrip(",") == f"{arrays[-1][1]}]":
            arrays.pop()
        elif arrays and arrays[-1][2]:
            item = arrays[-1][1] + "  "
            if line == f"{item}{{":
                start = number
            elif line.rstrip(",") == f"{item}}}":
                yield start, number


def _brief(text: str) -> str:
    """text on one line, cut to _WIDTH characters."""
    flat = " ".join(text.split())
    return flat if len(flat) <= _WIDTH else flat[:_WIDTH - 3] + "..."

def _describe(step: Step) -> str:
    """The step's source and what it did: its calls and how much they returned, or the start
    of its message and its length."""
    if step.tool_calls:
        calls = "; ".join(
            f"{call.function_name} {_brief(json.dumps(call.arguments, ensure_ascii=False))}"
            for call in step.tool_calls)
        returned = sum(len(result.content or "") for result in
                       (step.observation.results if step.observation else []))
        return f"{step.source}: {calls} -> {returned:,} chars"
    if step.extra and COMPACTION in step.extra:
        return f"{step.source}: compaction ({len(step.message):,} chars)"
    return f'{step.source}: "{_brief(step.message)}" ({len(step.message):,} chars)'


def _render(trajectory: Trajectory, prefix: str, indent: str, spans: Spans,
            lines: list[str]) -> None:
    """Add a line per step, each subagent's steps after the step its result came back to."""
    subs = {sub.trajectory_id: sub for sub in trajectory.subagent_trajectories or []}
    for step in trajectory.steps:
        span = spans.get(id(step))
        where = f" [lines {span[0]}-{span[1]}]" if span is not None else ""
        lines.append(f"{indent}{prefix}{step.step_id} {_describe(step)}{where}")
        for result in step.observation.results if step.observation else []:
            for ref in result.subagent_trajectory_ref or []:
                sub = subs.pop(ref.trajectory_id, None)
                if sub is not None:
                    _render(sub, f"{prefix}{step.step_id}.", indent + "  ", spans, lines)
    for sub_id, sub in subs.items():           # started, but no result brought it back
        _render(sub, f"{sub_id}.", indent + "  ", spans, lines)
