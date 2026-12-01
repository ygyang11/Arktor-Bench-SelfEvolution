"""Build an ATIF trajectory step by step. Each harness reads its own session format; the rules
of the format are kept here once."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from arktor_bench.trajectory.atif import (
    CALL_METRICS,
    COMPACTION,
    MAX_PROMPT_TOKENS,
    REASONING_TOKENS,
    Agent,
    FinalMetrics,
    Metrics,
    Observation,
    ObservationResult,
    Step,
    SubagentTrajectoryRef,
    ToolCall,
    Trajectory,
)


def usage(*, prompt: int | None = None, completion: int | None = None, cached: int | None = None,
          reasoning: int | None = None) -> Metrics:
    """One LLM call's metrics. Reasoning tokens, part of completion, go in extra. Costs are
    left out: harnesses report them in ways that do not compare."""
    return Metrics(prompt_tokens=prompt, completion_tokens=completion, cached_tokens=cached,
                   extra={REASONING_TOKENS: reasoning} if reasoning else None)


def tool_call(call_id: str, name: str, arguments: Any) -> ToolCall:
    """One tool call. Arguments that are not an object, such as a custom tool's free text, go
    under "input"."""
    return ToolCall(tool_call_id=call_id, function_name=name,
                    arguments=arguments if isinstance(arguments, dict) else {"input": arguments})


def _total(values: Sequence[int | None]) -> int | None:
    """The sum of the values that are known, or None if none is."""
    known = [value for value in values if value is not None]
    return sum(known) if known else None


class TrajectoryBuilder:
    """Collects steps in the order they happened and builds a valid trajectory: steps numbered
    from 1, each tool result on the step that made the call, and each subagent embedded with a
    reference from the result that returned it."""

    def __init__(self, agent: Agent, *, session_id: str | None = None,
                 trajectory_id: str | None = None) -> None:
        self._agent = agent
        self._session_id = session_id
        self._trajectory_id = trajectory_id
        self._steps: list[Step] = []
        self._callers: dict[str, Step] = {}           # tool_call_id -> the step that made it
        self._subagents: dict[str, Trajectory] = {}   # by trajectory_id
        self._calls: list[Metrics] = []                  # of system steps, see CALL_METRICS

    def user(self, message: str, *, timestamp: str | None = None) -> None:
        """A message to the agent, such as the instruction."""
        self._steps.append(Step(step_id=len(self._steps) + 1, source="user", message=message,
                                timestamp=timestamp))

    def agent(self, *, message: str = "", reasoning: str | None = None,
              tool_calls: Sequence[ToolCall] = (), metrics: Metrics | None = None,
              model_name: str | None = None, timestamp: str | None = None) -> None:
        """One LLM response: its text, reasoning and tool calls, and the call's metrics."""
        step = Step(step_id=len(self._steps) + 1, source="agent", message=message,
                    timestamp=timestamp, model_name=model_name, reasoning_content=reasoning or None,
                    tool_calls=list(tool_calls) or None, metrics=metrics)
        self._steps.append(step)
        for call in tool_calls:
            self._callers[call.tool_call_id] = step

    def tool_result(self, call_id: str, content: str, *,
                    subagent: Trajectory | None = None) -> None:
        """Attach a tool's output to the step that made the call, with the subagent it ran, if
        any; a subagent that returns more than once is embedded once. A result for an unknown
        call goes on the latest agent step without a call id, or is dropped if there is no agent
        step yet."""
        refs = None
        if subagent is not None:
            refs = [SubagentTrajectoryRef(trajectory_id=self._embed(subagent))]
        step = self._callers.get(call_id)
        source_call_id: str | None = call_id
        if step is None:
            source_call_id = None
            step = next((s for s in reversed(self._steps) if s.source == "agent"), None)
            if step is None:
                return
        if step.observation is None:
            step.observation = Observation(results=[])
        step.observation.results.append(ObservationResult(
            source_call_id=source_call_id, content=content, subagent_trajectory_ref=refs))

    def system(self, message: str, *, timestamp: str | None = None,
               extra: dict[str, Any] | None = None, metrics: Metrics | None = None) -> None:
        """A message from the agent's own program, not the model, such as an API error. With
        metrics, it came from an LLM call the program made for itself; its tokens count in the
        totals, though ATIF keeps step metrics to agent steps."""
        if metrics is not None:
            self._calls.append(metrics)
            extra = {**(extra or {}), CALL_METRICS: metrics.model_dump(exclude_none=True)}
        self._steps.append(Step(step_id=len(self._steps) + 1, source="system", message=message,
                                timestamp=timestamp, extra=extra))

    def subagent(self, trajectory: Trajectory) -> None:
        """Embed a subagent whose return was not recorded, so that it is kept anyway."""
        self._embed(trajectory)

    def compaction(self, summary: str, *, trigger: str | None = None,
                   pre_tokens: int | None = None, timestamp: str | None = None,
                   metrics: Metrics | None = None) -> None:
        """The context was compacted: a system step holding the summary the agent goes on from,
        with what triggered it and the prompt size before, where known, and the metrics of the
        call that wrote the summary, if recorded."""
        details = {key: value for key, value in (("trigger", trigger), ("pre_tokens", pre_tokens))
                   if value is not None}
        self.system(summary, timestamp=timestamp, extra={COMPACTION: details}, metrics=metrics)

    def build(self) -> Trajectory | None:
        """The trajectory, or None if no step was added."""
        if not self._steps:
            return None
        return Trajectory(session_id=self._session_id, trajectory_id=self._trajectory_id,
                          agent=self._agent, steps=self._steps,
                          final_metrics=self._final_metrics(),
                          subagent_trajectories=list(self._subagents.values()) or None)

    def _embed(self, subagent: Trajectory) -> str:
        """Register a subagent once and return its id, which it must have and not share."""
        sub_id = subagent.trajectory_id
        if sub_id is None:
            raise ValueError("a subagent trajectory needs a trajectory_id")
        if self._subagents.setdefault(sub_id, subagent) is not subagent:
            raise ValueError(f"another subagent trajectory has the trajectory_id {sub_id!r}")
        return sub_id

    def _final_metrics(self) -> FinalMetrics:
        """Token totals over the steps, the program's own calls and the subagents' totals. The
        largest prompt is that of this trajectory's agent steps: a subagent's context is
        separate."""
        steps = [step.metrics for step in self._steps if step.metrics is not None]
        own = steps + self._calls
        subs = [sub.final_metrics for sub in self._subagents.values()
                if sub.final_metrics is not None]
        reasoning = _total([(m.extra or {}).get(REASONING_TOKENS) for m in own]
                           + [(f.extra or {}).get(REASONING_TOKENS) for f in subs])
        largest = max((m.prompt_tokens for m in steps if m.prompt_tokens is not None),
                      default=None)
        extra = {key: value for key, value in
                 ((REASONING_TOKENS, reasoning), (MAX_PROMPT_TOKENS, largest)) if value is not None}
        return FinalMetrics(
            total_prompt_tokens=_total([m.prompt_tokens for m in own]
                                       + [f.total_prompt_tokens for f in subs]),
            total_completion_tokens=_total([m.completion_tokens for m in own]
                                           + [f.total_completion_tokens for f in subs]),
            total_cached_tokens=_total([m.cached_tokens for m in own]
                                       + [f.total_cached_tokens for f in subs]),
            total_steps=len(self._steps),
            extra=extra or None,
        )
