"""Trajectories in ATIF, the Agent Trajectory Interchange Format.

Field names and meanings follow the format. Values it has no field for go in extra, under the
keys below.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

REASONING_TOKENS = "reasoning_output_tokens"   # in Metrics.extra and FinalMetrics.extra
MAX_PROMPT_TOKENS = "max_prompt_tokens"        # in FinalMetrics.extra: the largest single prompt
COMPACTION = "compaction"                      # in Step.extra: the context was compacted here
# In Step.extra of a system step: the metrics of an LLM call the agent's program made for
# itself, such as a compaction. They count in the totals.
CALL_METRICS = "metrics"


class Agent(BaseModel):
    name: str
    version: str
    model_name: str | None = None
    tool_definitions: list[dict[str, Any]] | None = None   # the tools offered to the model
    model_config = {"extra": "forbid"}


class ToolCall(BaseModel):
    tool_call_id: str
    function_name: str
    arguments: dict[str, Any]
    model_config = {"extra": "forbid"}


class SubagentTrajectoryRef(BaseModel):
    trajectory_id: str                 # of a trajectory in the parent's subagent_trajectories
    model_config = {"extra": "forbid"}


class ObservationResult(BaseModel):
    source_call_id: str | None = None  # a tool call of the same step
    content: str | None = None
    subagent_trajectory_ref: list[SubagentTrajectoryRef] | None = None
    model_config = {"extra": "forbid"}


class Observation(BaseModel):
    results: list[ObservationResult]
    model_config = {"extra": "forbid"}


class Metrics(BaseModel):
    """One LLM call."""

    prompt_tokens: int | None = None   # cached ones included
    completion_tokens: int | None = None
    cached_tokens: int | None = None
    cost_usd: float | None = None
    extra: dict[str, Any] | None = None
    model_config = {"extra": "forbid"}


class Step(BaseModel):
    """One message. model_name, reasoning_content, tool_calls and metrics are for agent steps."""

    step_id: int                       # from 1, in order
    timestamp: str | None = None       # ISO 8601
    source: Literal["system", "user", "agent"]
    model_name: str | None = None
    message: str
    reasoning_content: str | None = None
    tool_calls: list[ToolCall] | None = None
    observation: Observation | None = None
    metrics: Metrics | None = None
    extra: dict[str, Any] | None = None
    model_config = {"extra": "forbid"}


class FinalMetrics(BaseModel):
    """Totals over the steps, subagents included."""

    total_prompt_tokens: int | None = None
    total_completion_tokens: int | None = None
    total_cached_tokens: int | None = None
    total_cost_usd: float | None = None
    total_steps: int | None = None     # the steps of this trajectory alone
    extra: dict[str, Any] | None = None
    model_config = {"extra": "forbid"}


class Trajectory(BaseModel):
    schema_version: Literal["ATIF-v1.7"] = "ATIF-v1.7"
    session_id: str | None = None
    trajectory_id: str | None = None   # required, and unique among siblings, for a subagent
    agent: Agent
    steps: list[Step] = Field(min_length=1)
    final_metrics: FinalMetrics | None = None
    subagent_trajectories: list[Trajectory] | None = None
    model_config = {"extra": "forbid"}
