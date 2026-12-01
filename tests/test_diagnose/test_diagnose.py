from __future__ import annotations

import json
import shutil
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import Any, get_args

import pytest

import arktor_bench.diagnose.diagnose as diagnose_module
from arktor_bench.config import BenchConfig, HarnessInvocation, RunConfig
from arktor_bench.datasets.loader import load_dataset
from arktor_bench.datasets.task_dir import load_task
from arktor_bench.diagnose.diagnose import (
    TASK_DIR,
    NothingToDiagnose,
    _chosen,
    _records,
    _sources,
    diagnose,
)
from arktor_bench.harness.base import Harness
from arktor_bench.harness.oracle import Oracle
from arktor_bench.models.diagnosis import CATEGORIES, Hack
from arktor_bench.models.result import AgentPhase, RunAborted, TrialResult
from arktor_bench.models.task import TaskSpec
from arktor_bench.records.layout import read_run, record_run, trial_dir
from arktor_bench.run.runner import run

FIXTURES = Path(__file__).parents[1] / "fixtures"
_AGENT = AgentPhase(started_at="2026-11-24T10:00:00Z", finished_at="2026-11-24T10:05:00Z")


@pytest.fixture
def pack(tmp_path: Path) -> Path:
    """A dataset of three tasks: A, B and C."""
    for task_id in ("A", "B", "C"):
        shutil.copytree(FIXTURES / "packs" / "general" / "T001_min", tmp_path / "pack" / task_id)
    return tmp_path / "pack"


@pytest.fixture
def config(pack: Path) -> BenchConfig:
    return BenchConfig(datasets={"demo": {"path": str(pack)}},
                       analysis={"model": "judge", "base_url": "https://relay.example.com/v1"})


def _run(run_dir: Path, pack: Path, rewards: dict[str, list[float]], *,
         harness: str = "oracle", dataset: str = "demo") -> Path:
    """A run whose trials of each task got these rewards."""
    tasks = [load_task(pack / task_id) for task_id in rewards]
    record_run(run_dir, dataset=dataset, version=None, tasks=tasks,
               harnesses={harness: Oracle(HarnessInvocation())},
               trials=max(len(r) for r in rewards.values()), judge=None)
    for task_id, task_rewards in rewards.items():
        for attempt, reward in enumerate(task_rewards, 1):
            trial = trial_dir(run_dir, harness, task_id, attempt)
            trial.mkdir(parents=True, exist_ok=True)
            result = TrialResult(agent=_AGENT, reward=reward)
            (trial / "result.json").write_text(result.model_dump_json())
    return run_dir


async def test_every_problem_with_the_inputs_is_listed(pack: Path, config: BenchConfig,
                                                       tmp_path: Path) -> None:
    good = _run(tmp_path / "eval", pack, {"A": [0.0]})
    other = _run(tmp_path / "other" / "run", pack, {"A": [0.0]}, dataset="elsewhere")
    same_name = _run(tmp_path / "again" / "eval", pack, {"A": [1.0]})
    with pytest.raises(ValueError) as raised:
        await diagnose([good, tmp_path / "empty", other, same_name], config=config)
    assert str(raised.value).splitlines()[1:] == [
        f"  {tmp_path / 'empty'} is not a run directory: it has no readable run.json",
        "  run directories must have different names: eval",
        f"  {other} ran elsewhere, not demo as the first did"]


def test_sources_are_the_runs_harnesses_or_the_named_ones(pack: Path, tmp_path: Path) -> None:
    eval_run = _run(tmp_path / "eval", pack, {"A": [0.0]})
    rollouts = _run(tmp_path / "rollouts", pack, {"A": [1.0]}, harness="arktor")
    records = _records([eval_run, rollouts])
    assert _sources(records, ()) == [(eval_run, "oracle"), (rollouts, "arktor")]
    assert _sources(records, ["arktor"]) == [(rollouts, "arktor")]
    with pytest.raises(ValueError, match="no run has the harness codex; they have arktor, oracle"):
        _sources(records, ["codex"])


def test_a_task_is_chosen_when_it_fell_short(pack: Path, config: BenchConfig,
                                             tmp_path: Path) -> None:
    eval_run = _run(tmp_path / "eval", pack, {"A": [1.0, 0.0], "B": [1.0, 1.0]})
    rollouts = _run(tmp_path / "rollouts", pack, {"C": [0.5]}, harness="arktor")
    (pack / "C" / "instruction.md").write_text("Since reworded.\n")   # the rollout ran the old one
    records = _records([eval_run, rollouts])
    sources = _sources(records, ())
    dataset = load_dataset("demo", config.datasets)

    def chosen(tasks: Sequence[str] = (), include_passed: bool = False) -> list[str]:
        return [task.id for task in _chosen(records, sources, dataset, tasks, include_passed)]

    assert chosen() == ["A"]
    assert chosen(include_passed=True) == ["A", "B"]
    assert chosen(["B"]) == ["B"]                           # named: chosen though it passed
    with pytest.raises(ValueError, match="tasks named more than once: B"):
        chosen(["B", "B"])
    with pytest.raises(ValueError, match="no counted execution of the current version of C"):
        chosen(["C"])
    with pytest.raises(NothingToDiagnose, match="no task to diagnose"):
        _chosen(records, [(rollouts, "arktor")], dataset, (), False)


async def test_diagnose_prepares_what_is_not_done_and_hands_it_to_the_runner(
        monkeypatch: pytest.MonkeyPatch, pack: Path, config: BenchConfig,
        tmp_path: Path) -> None:
    gathered: list[str] = []
    seen: list[dict[str, Any]] = []

    async def no_images() -> set[str]:
        return set()

    async def gather(dest: Path, task: TaskSpec, sources: Sequence[tuple[Path, str]], *,
                     keep: Collection[str]) -> list[str]:
        gathered.append(task.id)
        dest.mkdir(parents=True)
        return ["runs/eval/oracle/1"]

    async def fake_run(tasks: Sequence[TaskSpec], harnesses: dict[str, Harness], *,
                       trials: int, out: Path, config: RunConfig) -> list[Any]:
        for task in tasks:
            materials = task.environment.mounts["/workspace"]
            seen.append({"task": task.id, "harnesses": list(harnesses),
                         "materials": sorted(p.name for p in materials.iterdir()),
                         "concurrency": config.concurrency})
            trial = trial_dir(out, "analysis", task.id, 1)
            trial.mkdir(parents=True, exist_ok=True)
            (trial / "result.json").write_text(TrialResult(agent=_AGENT, reward=1.0)
                                               .model_dump_json())
        return []

    monkeypatch.setattr(diagnose_module, "local_image_ids", no_images)
    monkeypatch.setattr(diagnose_module, "gather", gather)
    monkeypatch.setattr(diagnose_module, "run", fake_run)
    eval_run = _run(tmp_path / "eval", pack, {"A": [0.0], "B": [1.0]})
    monkeypatch.chdir(eval_run)
    out = await diagnose([Path(".")], config=config)            # named by its real directory
    assert out == eval_run / "diagnosis"
    assert (gathered, seen) == (["A"], [{"task": "A", "harnesses": ["analysis"],
                                         "materials": ["check.py", "taxonomy.json"],
                                         "concurrency": 4}])
    record = read_run(out)
    assert (record.dataset, list(record.tasks), list(record.harnesses), record.trials) == (
        "demo", ["A"], ["analysis"], 1)
    assert record.origin == {"runs": {str(eval_run): {"harnesses": ["oracle"], "trials": 1}}}
    assert json.loads(diagnose_module._taxonomy()) == {"categories": {side: {c: list(s) for c, s in cats.items()}
                                       for side, cats in CATEGORIES.items()},
                        "hacks": ["none", "leak", "tamper", "gaming"]}
    gathered.clear()
    await diagnose([eval_run], tasks=["B"], config=config)      # A is done; B is new
    assert gathered == ["B"]
    assert list(read_run(out).tasks) == ["A", "B"]
    failed = trial_dir(out, "analysis", "B", 1)
    (failed / "result.json").write_text(TrialResult(agent=_AGENT, reward=0.0).model_dump_json())
    (failed / "stale").touch()
    gathered.clear()
    await diagnose([eval_run], tasks=["B"], config=config)      # B failed the check: made anew
    assert gathered == ["B"] and not (failed / "stale").exists()
    _run(eval_run, pack, {"A": [0.0, 1.0]})                     # the run has a second attempt
    with pytest.raises(RunAborted, match="origin"):
        await diagnose([eval_run], config=config)


def test_the_prompt_explains_every_category_and_hack() -> None:
    prompt = (TASK_DIR / "instruction.md").read_text()
    names = [name for categories in CATEGORIES.values() for category, subcategories in
             categories.items() for name in (category, *subcategories)]
    missing = [name for name in [*names, *get_args(Hack)] if f"`{name}`" not in prompt]
    assert missing == []


@pytest.mark.docker
async def test_a_run_is_diagnosed_into_its_diagnosis_directory(
        monkeypatch: pytest.MonkeyPatch, pack: Path, config: BenchConfig,
        tmp_path: Path) -> None:
    """The stand-in diagnosis task and an oracle stand in for the prompt and the analyst."""
    oracle = {"oracle": Oracle(HarnessInvocation())}
    task = load_task(pack / "A")
    record_run(tmp_path / "eval", dataset="demo", version=None, tasks=[task], harnesses=oracle,
               trials=1, judge=None)
    await run([task], oracle, trials=1, out=tmp_path / "eval", config=RunConfig())
    monkeypatch.setattr(diagnose_module, "TASK_DIR", FIXTURES / "diagnosis")
    monkeypatch.setattr(diagnose_module, "analyst", lambda _: Oracle(HarnessInvocation()))
    out = await diagnose([tmp_path / "eval"], tasks=["A"], config=config)
    written = trial_dir(out, "analysis", "A", 1) / "artifacts" / "output" / "diagnosis.json"
    assert json.loads(written.read_text()) == {
        "executions": ["runs/eval/oracle/1"], "outlines": True, "writable": False, "task": True}
