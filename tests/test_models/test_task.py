from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from arktor_bench.models import EnvironmentSpec, TaskSpec


@pytest.mark.parametrize("fields", [{}, {"image": "org/img:1", "build_context": Path("/t/env")}])
def test_environment_needs_exactly_one_source(fields: dict[str, object]) -> None:
    with pytest.raises(ValidationError, match="exactly one of image / build_context"):
        EnvironmentSpec.model_validate(fields)


def test_task_defaults_follow_harbor() -> None:
    t = TaskSpec(id="t", dir=Path("/t"), instruction="Do.",
                 environment=EnvironmentSpec(image="org/img:1"))
    assert (t.agent.timeout_sec, t.agent.network, t.agent.user) == (None, "public", None)
    assert (t.verifier.timeout_sec, t.verifier.network, t.verifier.environment) == (
        600.0, "public", None)
    assert (t.environment.gpus, t.artifacts, t.verifier.collect) == (0, [], [])


def test_task_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        TaskSpec(id="t", dir=Path("/t"), instruction="Do.",
                 environment=EnvironmentSpec(image="org/img:1"), prompt="old field")
