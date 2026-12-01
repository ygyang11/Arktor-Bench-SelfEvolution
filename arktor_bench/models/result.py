"""result.json: what each phase of a trial did, the status derived from it, and the
exceptions that carry a phase failure or stop the run."""

from __future__ import annotations

from typing import Literal

from pydantic import AwareDatetime, BaseModel, model_validator

from arktor_bench.trajectory.atif import FinalMetrics

Status = Literal[
    "completed", "agent_error", "agent_timeout", "model_error", "verifier_error", "env_error",
]
COUNTED: frozenset[Status] = frozenset({"completed", "agent_error", "agent_timeout"})
RERUN: frozenset[Status] = frozenset({"env_error", "model_error"})   # when a run is resumed

# The kind of error that ended the agent phase decides the status. Unknown kinds are agent_error.
AGENT_PHASE_STATUS: dict[str, Status] = {
    # the agent itself
    "timeout": "agent_timeout",
    "exit_nonzero": "agent_error",
    "max_turns": "agent_error",              # or a step / budget limit
    "context_exceeded": "agent_error",
    "output_exceeded": "agent_error",
    "refused": "agent_error",
    # the model service
    "rate_limited": "model_error",
    "usage_limited": "model_error",
    "overloaded": "model_error",
    "server_error": "model_error",
    "connection_error": "model_error",       # or a stalled stream / request timeout
    # Docker or Bench under the running agent
    "environment_failed": "env_error",
}
FATAL_KINDS = frozenset({"auth_failed", "model_not_found"})   # configuration: abort the run


class PhaseError(Exception):
    """Raised inside a phase. The trial records its kind and message as the phase's error."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind


class RunAborted(Exception):
    """A failure every trial would repeat, such as a fatal kind or a failed toolchain fetch.
    The run stops and this trial is not recorded."""


class ErrorInfo(BaseModel):
    kind: str
    message: str
    model_config = {"extra": "forbid"}


class Phase(BaseModel):
    started_at: AwareDatetime                     # with a timezone, so durations can be taken
    finished_at: AwareDatetime
    error: ErrorInfo | None = None
    model_config = {"extra": "forbid"}


class AgentPhase(Phase):
    exit_code: int | None = None         # None if killed at the timeout, or Docker failed under it
    metrics: FinalMetrics | None = None  # the trajectory's totals; None without one


def _failed(phase: Phase | None) -> bool:
    return phase is not None and phase.error is not None


class TrialResult(BaseModel):
    """A phase that did not run is absent. The status is always re-derived from the phases."""

    status: Status = "completed"
    reward: float | None = None         # None without a valid reward
    environment: Phase | None = None
    setup: Phase | None = None
    agent: AgentPhase | None = None
    collect: Phase | None = None
    verify: Phase | None = None
    model_config = {"extra": "forbid"}

    @model_validator(mode="after")
    def _derive_status(self) -> TrialResult:
        """A failed environment or setup comes first, then a failed verify, then how the agent
        phase ended."""
        error = self.agent.error if self.agent is not None else None
        agent = AGENT_PHASE_STATUS.get(error.kind, "agent_error") if error else "completed"
        if _failed(self.environment) or _failed(self.setup) or agent == "env_error":
            self.status = "env_error"
        elif _failed(self.verify):
            self.status = "verifier_error"
        else:
            self.status = agent
        return self
