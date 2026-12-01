from __future__ import annotations

from datetime import UTC, datetime

import pytest

from arktor_bench.models.result import AgentPhase, ErrorInfo, Phase, TrialResult

T0 = datetime(2026, 1, 1, tzinfo=UTC)


def _phase(kind: str | None = None) -> Phase:
    return Phase(started_at=T0, finished_at=T0,
                 error=None if kind is None else ErrorInfo(kind=kind, message=""))


def _agent(kind: str | None = None) -> AgentPhase:
    return AgentPhase(started_at=T0, finished_at=T0,
                      error=None if kind is None else ErrorInfo(kind=kind, message=""))


@pytest.mark.parametrize(("phases", "status"), [
    ({"environment": _phase("image_pull_failed")}, "env_error"),
    ({"environment": _phase(), "setup": _phase("unexpected")}, "env_error"),
    ({"agent": _agent("environment_failed")}, "env_error"),
    ({"agent": _agent("timeout"), "verify": _phase("test_timeout")}, "verifier_error"),
    ({"agent": _agent("rate_limited"), "verify": _phase()}, "model_error"),
    ({"agent": _agent("usage_limited"), "verify": _phase()}, "model_error"),
    ({"agent": _agent("timeout"), "verify": _phase()}, "agent_timeout"),
    ({"agent": _agent("max_turns"), "verify": _phase()}, "agent_error"),
    ({"agent": _agent("some_new_kind"), "verify": _phase()}, "agent_error"),
    ({"agent": _agent(), "collect": _phase("collect_failed"), "verify": _phase()}, "completed"),
])
def test_status_follows_the_precedence(phases: dict[str, Phase], status: str) -> None:
    assert TrialResult(**phases).status == status


def test_a_phase_time_needs_a_timezone() -> None:
    with pytest.raises(ValueError, match="timezone"):
        Phase(started_at=datetime(2026, 1, 1), finished_at=T0)


def test_status_is_rederived_on_load() -> None:
    stored = TrialResult(environment=_phase("image_build_failed")).model_dump(mode="json")
    stored["status"] = "completed"
    assert TrialResult.model_validate(stored).status == "env_error"
