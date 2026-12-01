from __future__ import annotations

import shutil
import subprocess
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest
from support import FakeLLM

from arktor_bench.environment import image
from arktor_bench.trajectory.record import StepRecord, TokenUsage, ToolEvent, TrajectoryRecord

# --- external-resource gates: skip a marked test unless its flag is passed ---

_GATES = {"llm": "--run-llm", "docker": "--run-docker"}


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--run-llm", action="store_true", default=False,
                     help="run tests that need a real LLM API")
    parser.addoption("--run-docker", action="store_true", default=False,
                     help="run tests that need a Docker daemon")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for marker, flag in _GATES.items():
        if config.getoption(flag):
            continue
        skip = pytest.mark.skip(reason=f"pass {flag} to run")
        for item in items:
            if marker in item.keywords:
                item.add_marker(skip)


@pytest.fixture(scope="session", autouse=True)
def _remove_built_images(request: pytest.FixtureRequest) -> Iterator[None]:
    """With --run-docker, remove the images the tests build at the end, and only those: not
    the images they pull, nor those a Bench run on the same machine builds meanwhile."""
    if not request.config.getoption("--run-docker"):
        yield
        return
    built: set[str] = set()
    named = image._built_ref

    async def recorded(context: Path, name: str) -> str:
        ref = await named(context, name)
        built.add(ref)
        return ref

    patch = pytest.MonkeyPatch()
    patch.setattr(image, "_built_ref", recorded)
    yield
    patch.undo()
    if built:
        subprocess.run(["docker", "image", "rm", *sorted(built)], capture_output=True,
                       check=False)


# --- fixtures ---

_FIXTURE_PACK = Path(__file__).parent / "fixtures" / "packs" / "general"


@pytest.fixture
def tmp_pack(tmp_path: Path) -> Path:
    """A copy of the minimal fixture pack (one task: T001_min) under a tmp dir."""
    dest = tmp_path / "general"
    shutil.copytree(_FIXTURE_PACK, dest)
    return dest


@pytest.fixture
def fake_llm() -> Callable[[Sequence[Any]], FakeLLM]:
    return FakeLLM


@pytest.fixture
def sample_trajectory() -> TrajectoryRecord:
    """A multi-step trajectory exercising clipping, media, dedup, and the run-outcome tail."""
    repeated = ToolEvent(name="shell", args="ls -la", is_error=False, output="beta " * 9000)
    return TrajectoryRecord(
        steps=[
            StepRecord(index=0, think="alpha " * 6000, response="short reply", tools=[repeated]),
            StepRecord(index=1, tools=[repeated]),                          # dup -> "(same as step 0)"
            StepRecord(index=2, tools=[ToolEvent(name="img", args="load",
                                                 is_error=False, output="\x00\x00\x00media-bytes")]),
            StepRecord(index=3, tools=[ToolEvent(name="bad", args="x",
                                                 is_error=True, output="boom error")]),
        ],
        tokens=TokenUsage(input=1000, cached_input=200, output=500, reasoning=100),
        cap_hit=True, error="transport failed 503",
    )
