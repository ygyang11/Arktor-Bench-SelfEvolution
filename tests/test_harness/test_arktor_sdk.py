from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from arktor_bench.config import HarnessConfigs, HarnessInvocation
from arktor_bench.datasets.task_dir import load_task
from arktor_bench.environment.container import Container
from arktor_bench.harness import create_harness
from arktor_bench.harness.arktor_sdk import ArktorSdk
from arktor_bench.harness.base import AgentContext

RECORD = Path(__file__).parent / "fixtures" / "arktor" / "record.jsonl"
TASK = Path(__file__).parents[1] / "fixtures" / "packs" / "general" / "T001_min"
CONFIG = HarnessInvocation(command=["python", "-m", "baselines.comagent"],
                           record_file="~/.comagent/record.jsonl")


def test_a_method_is_created_by_name() -> None:
    harness = create_harness("arktor_sdk.comagent",
                             HarnessConfigs(arktor_sdk={"comagent": CONFIG}))
    assert isinstance(harness, ArktorSdk)
    assert (harness.name, harness.method, harness.sessions) == (
        "arktor_sdk", "comagent", (".comagent/record.jsonl",))


def test_command_runs_the_method_on_the_toolchain_python() -> None:
    harness = ArktorSdk("comagent", CONFIG.model_copy(update={"args": ["--rounds", "3"]}))
    ctx = AgentContext(container=Container("c", "/app", "root"), task=load_task(TASK),
                       user="root", home="/root", workdir="/app", executable="/opt/arktor")
    command = harness.command(ctx)
    assert command.argv == ["/opt/arktor-bench/arktor_sdk/tools/arktor/bin/python", "-m",
                            "baselines.comagent", "--rounds", "3"]
    assert command.stdin == ctx.task.instruction


def test_parse_reads_the_record_the_method_wrote(tmp_path: Path) -> None:
    harness = ArktorSdk("comagent", CONFIG)
    with pytest.raises(ValueError, match="must pass RecordingHooks"):
        harness.parse(tmp_path)
    record = tmp_path / "sessions" / ".comagent" / "record.jsonl"
    record.parent.mkdir(parents=True)
    shutil.copy(RECORD, record)
    output = harness.parse(tmp_path)
    assert output.error is None                # only the exit code tells
    assert output.trajectory is not None
    assert (output.trajectory.agent.name, output.trajectory.agent.version) == (
        "arktor_sdk.comagent", "0.6.0")
