from __future__ import annotations

import re
import shutil
from pathlib import Path
from types import TracebackType
from typing import Any

import pytest
import yaml
from pydantic import BaseModel

import arktor_bench.report.report as report_module
from arktor_bench.config import AnalysisConfig, HarnessInvocation
from arktor_bench.datasets.task_dir import load_task
from arktor_bench.harness.oracle import Oracle
from arktor_bench.models.diagnosis import Diagnosis
from arktor_bench.models.result import AgentPhase, TrialResult
from arktor_bench.records.layout import record_run, trial_dir
from arktor_bench.report.report import report

FIXTURES = Path(__file__).parents[1] / "fixtures"
CONFIG = AnalysisConfig(model="judge", base_url="https://relay.example.com/v1")
_AGENT = AgentPhase(started_at="2026-11-24T10:00:00Z", finished_at="2026-11-24T10:05:00Z")


class _LLM:
    """Makes one skill, named by its bucket, of every id in a prompt, and one it cannot trace;
    a merge returns a single skill of all candidates."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    async def __aenter__(self) -> _LLM:
        return self

    async def __aexit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                        tb: TracebackType | None) -> None:
        return None

    async def complete(self, prompt: str, out: type[BaseModel], *, system: str | None = None,
                       context: dict[str, object] | None = None) -> BaseModel:
        self.prompts.append(prompt)
        ids = re.findall(r"^\[([^\]]+)\]", prompt, re.MULTILINE)
        name = re.search(r"subcategory (\w+)", prompt)[1]            # type: ignore[index]
        return out.model_validate({"skills": [
            {"name": f"skill-{name}", "description": "Does it: when needed.",
             "body": "## When to use\n\nAlways.", "members": ids},
            {"name": "untraced", "description": "d", "body": "b", "members": ["Z#9"]}]})


def _entry(kind: str, side: str, owners: list[str], category: str, subcategory: str,
           executions: list[str]) -> dict[str, Any]:
    return {"kind": kind, "side": side, "owners": owners, "category": category,
            "subcategory": subcategory, "finding": "f", "principle": "p", "conditions": "c",
            "executions": executions}


def _diagnosis(entries: list[dict[str, Any]], hack: str = "none") -> str:
    return Diagnosis.model_validate({
        "task": {"summary": "s", "features": "python"},
        "executions": {"runs/eval/arktor/1": {"summary": "it read the fix from git", "hack": hack}},
        "entries": entries}).model_dump_json()


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    """A run whose diagnosis passed for tasks A and B, and failed the check for C."""
    pack = tmp_path / "pack"
    for task_id in ("A", "B", "C"):
        shutil.copytree(FIXTURES / "packs" / "general" / "T001_min", pack / task_id)
    run = tmp_path / "eval"
    record_run(run / "diagnosis", dataset="demo", version=None,
               tasks=[load_task(pack / t) for t in ("A", "B", "C")],
               harnesses={"analysis": Oracle(HarnessInvocation())}, trials=1, judge=None,
               origin={"runs": {str(run): {"harnesses": ["arktor"], "trials": 1}}})
    probe = _entry("problem", "model", ["m1", "m2"], "exploration", "probe", ["runs/eval/arktor/1"])
    written = {
        "A": (1.0, _diagnosis([probe, _entry("problem", "harness", ["arktor"], "tools", "error",
                                             ["runs/eval/arktor/1"])], hack="leak")),
        "B": (1.0, _diagnosis([_entry("strategy", "model", ["m1"], "exploration", "probe",
                                      ["runs/eval/arktor/1"])])),
        "C": (0.0, _diagnosis([probe])),
    }
    for task_id, (reward, text) in written.items():
        trial = trial_dir(run / "diagnosis", "analysis", task_id, 1)
        (trial / "artifacts" / "output").mkdir(parents=True)
        (trial / "artifacts" / "output" / "diagnosis.json").write_text(text)
        (trial / "result.json").write_text(
            TrialResult(agent=_AGENT, reward=reward).model_dump_json())
    return run


async def test_each_bucket_s_skills_are_written(monkeypatch: pytest.MonkeyPatch,
                                                run_dir: Path) -> None:
    llm = _LLM()
    monkeypatch.setattr(report_module, "StructuredLLM", lambda config: llm)
    files = await report(run_dir, config=CONFIG)
    assert [p.relative_to(run_dir / "report").as_posix() for p in files] == [
        "skills/model/m1/skill-probe/SKILL.md", "skills/model/m2/skill-probe/SKILL.md",
        "skills/harness/arktor/skill-error/SKILL.md"]
    assert len(llm.prompts) == 3                     # C's diagnosis failed the check: not read
    assert "[A#1] problem; the task: python" in llm.prompts[0]
    text = files[0].read_text()
    meta = yaml.safe_load(text.split("---")[1])
    assert meta == {"name": "skill-probe", "description": "Does it: when needed.",
                    "metadata": {"side": "model", "owner": "m1", "category": "exploration",
                                 "subcategory": "probe"}}
    assert "## When to use\n\nAlways.\n\n## Sources\n\nEntries: 2; tasks: A, B." in text
    assert f"- A#1: {run_dir}/harness/arktor/A/1\n- B#1: {run_dir}/harness/arktor/B/1\n" in text
    overview = (run_dir / "report" / "report.md").read_text()
    assert "Diagnoses that passed the check: 2. Skills: 2 for the model side, 1 for harnesses." in (
        overview)
    assert "## Model: m1\n\n| Category | Subcategory | Problems | Tasks |\n|---|---|---|---|\n" \
           "| exploration | probe | 1 | 1 |" in overview
    assert "| [skill-probe](skills/model/m1/skill-probe/SKILL.md) | Does it: when needed. | 2 |" in (
        overview)
    assert "| A | runs/eval/arktor/1 | leak | it read the fix from git |" in overview


async def test_a_big_bucket_is_induced_in_batches_and_merged(monkeypatch: pytest.MonkeyPatch,
                                                             run_dir: Path) -> None:
    llm = _LLM()
    monkeypatch.setattr(report_module, "StructuredLLM", lambda config: llm)
    monkeypatch.setattr(report_module, "BATCH", 1)
    files = await report(run_dir, config=CONFIG)
    m1 = [p for p in llm.prompts if "the model m1" in p]
    assert [re.findall(r"^\[([^\]]+)\]", p, re.MULTILINE) for p in m1] == [
        ["A#1"], ["B#1"], ["c1", "c2"]]               # two inductions, then the merge
    assert "Entries: 2; tasks: A, B." in files[0].read_text()


async def test_the_report_is_written_anew(monkeypatch: pytest.MonkeyPatch,
                                          run_dir: Path) -> None:
    monkeypatch.setattr(report_module, "StructuredLLM", lambda config: _LLM())
    (run_dir / "report" / "skills" / "old").mkdir(parents=True)
    await report(run_dir, config=CONFIG)
    assert not (run_dir / "report" / "skills" / "old").exists()


async def test_a_run_needs_a_diagnosis_that_passed(run_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="has no diagnosis run; run diagnose first"):
        await report(tmp_path / "pack", config=CONFIG)
    for task_id in ("A", "B"):
        (trial_dir(run_dir / "diagnosis", "analysis", task_id, 1) / "result.json").write_text(
            TrialResult(agent=_AGENT, reward=0.0).model_dump_json())
    with pytest.raises(ValueError, match="passed the check"):
        await report(run_dir, config=CONFIG)


class _Named(_LLM):
    """Gives every bucket two skills under one awkward name, or none."""

    def __init__(self, names: list[str]) -> None:
        super().__init__()
        self.names = names

    async def complete(self, prompt: str, out: type[BaseModel], *, system: str | None = None,
                       context: dict[str, object] | None = None) -> BaseModel:
        ids = re.findall(r"^\[([^\]]+)\]", prompt, re.MULTILINE)
        return out.model_validate({"skills": [
            {"name": name, "description": "d", "body": "b", "members": ids}
            for name in self.names]})


async def test_skill_names_are_made_valid_and_numbered(monkeypatch: pytest.MonkeyPatch,
                                                       run_dir: Path) -> None:
    monkeypatch.setattr(report_module, "StructuredLLM", lambda config: _Named(["Fix It!", "fix it"]))
    files = await report(run_dir, config=CONFIG)
    m1 = [p for p in files if "/model/m1/" in p.as_posix()]
    assert [p.parent.name for p in m1] == ["fix-it", "fix-it-2"]
    assert [yaml.safe_load(p.read_text().split("---")[1])["name"] for p in m1] == [
        "fix-it", "fix-it-2"]


async def test_no_skill_still_makes_a_report(monkeypatch: pytest.MonkeyPatch,
                                             run_dir: Path) -> None:
    monkeypatch.setattr(report_module, "StructuredLLM", lambda config: _Named([]))
    (run_dir / "report").mkdir()
    (run_dir / "report" / "old.md").write_text("old\n")
    assert await report(run_dir, config=CONFIG) == []
    assert sorted(p.name for p in (run_dir / "report").iterdir()) == ["report.md"]
    assert not (run_dir / "report.tmp").exists()
    assert "| exploration | probe | 1 | 1 |\n\nNo skills.\n" in (
        run_dir / "report" / "report.md").read_text()


async def test_a_candidate_the_merge_leaves_out_is_kept(monkeypatch: pytest.MonkeyPatch,
                                                        run_dir: Path) -> None:
    class Forgetful(_LLM):
        async def complete(self, prompt: str, out: type[BaseModel], *, system: str | None = None,
                           context: dict[str, object] | None = None) -> BaseModel:
            if "[c1]" not in prompt:
                return await super().complete(prompt, out)
            return out.model_validate({"skills": [            # merges only c1
                {"name": "merged", "description": "d", "body": "b", "members": ["c1"]}]})

    monkeypatch.setattr(report_module, "StructuredLLM", lambda config: Forgetful())
    monkeypatch.setattr(report_module, "BATCH", 1)
    files = await report(run_dir, config=CONFIG)
    m1 = [p for p in files if "/model/m1/" in p.as_posix()]
    assert [p.parent.name for p in m1] == ["merged", "skill-probe"]
    assert "Entries: 1; tasks: B." in m1[1].read_text()