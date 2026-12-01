"""report: skills induced from a run's diagnoses, for the model side and for each harness."""

from __future__ import annotations

import asyncio
import re
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple

import yaml
from pydantic import BaseModel

from arktor_bench.config import AnalysisConfig
from arktor_bench.llm import FatalLLMError, StructuredLLM
from arktor_bench.models.diagnosis import Diagnosis, Entry, Side
from arktor_bench.records.layout import RunRecord, read_result, read_run, trial_dir
from arktor_bench.records.workspace import ANALYST, DIAGNOSIS, DIAGNOSIS_FILE, RUNS
from arktor_bench.report import prompts
from arktor_bench.utils.files import write_atomic
from arktor_bench.utils.log import log
from arktor_bench.utils.progress import Progress

REPORT = "report"                 # under the run directory
BATCH = 100                       # entries per induction; a bigger bucket is split


class Skill(BaseModel):
    name: str                     # kebab-case: its directory
    description: str              # what it is for and when to use it
    body: str                     # SKILL.md's body, in the side's sections
    members: list[str]            # the ids of what it was built from
    model_config = {"extra": "forbid"}


class Skills(BaseModel):
    """What an induction or a merge returns."""

    skills: list[Skill]
    model_config = {"extra": "forbid"}


class Bucket(NamedTuple):
    side: Side
    owner: str
    category: str
    subcategory: str


async def report(run_dir: Path, *, config: AnalysisConfig) -> list[Path]:
    """Induce the skills of run_dir's diagnoses, a few buckets at a time in a Progress, and
    write run_dir/report anew. Returns the skills' files. Raises ValueError if no diagnosis
    passed the check."""
    try:
        record = read_run(run_dir / DIAGNOSIS)
    except (OSError, ValueError) as e:
        raise ValueError(f"{run_dir} has no diagnosis run; run diagnose first ({e})") from e
    diagnoses = _read(run_dir / DIAGNOSIS, record)
    if not diagnoses:
        raise ValueError(f"no diagnosis in {run_dir / DIAGNOSIS} passed the check")
    buckets = _buckets(diagnoses)
    features = {task: diagnosis.task.features for task, diagnosis in diagnoses.items()}
    skills: dict[Bucket, list[Skill]] = {}
    slots = asyncio.Semaphore(config.concurrency)

    async def one(llm: StructuredLLM, bucket: Bucket, progress: Progress) -> None:
        async with slots:
            label = f"{bucket.side} {bucket.owner} {bucket.category}.{bucket.subcategory}"
            with progress.trial(label):
                skills[bucket] = await _induce(llm, bucket, buckets[bucket], features)
            progress.finished(f"{label}: {len(skills[bucket])} skills")

    try:
        async with StructuredLLM(config) as llm:
            with Progress(len(buckets)) as progress:
                async with asyncio.TaskGroup() as group:
                    for bucket in buckets:
                        group.create_task(one(llm, bucket, progress))
    except* (FatalLLMError, RuntimeError) as failed:      # a bucket's call that never worked
        raise failed.exceptions[0] from None
    out, staging = run_dir / REPORT, run_dir / f"{REPORT}.tmp"   # the old report stays until
    shutil.rmtree(staging, ignore_errors=True)                     # the new one is whole
    staging.mkdir()
    runs = {Path(path).name: path for path in (record.origin or {}).get("runs", {})}
    written: list[tuple[Bucket, Skill, Path]] = []
    for bucket in buckets:
        for skill in skills[bucket]:
            directory = _skill_dir(staging, bucket, skill, [p.parent for _, _, p in written])
            directory.mkdir(parents=True)
            write_atomic(directory / "SKILL.md", _skill_md(
                skill, directory.name, bucket, _sources(skill, diagnoses, runs)))
            written.append((bucket, skill, directory / "SKILL.md"))
    write_atomic(staging / "report.md", _render(diagnoses, buckets, written, staging))
    shutil.rmtree(out, ignore_errors=True)
    staging.rename(out)
    return [out / path.relative_to(staging) for _, _, path in written]


def _read(diagnosis_dir: Path, record: RunRecord) -> dict[str, Diagnosis]:
    """The diagnosis of each task whose diagnosis trial passed the check."""
    found: dict[str, Diagnosis] = {}
    for task in record.tasks:
        trial = trial_dir(diagnosis_dir, ANALYST, task, 1)
        result = read_result(trial)
        if result is None or result.reward != 1:
            continue
        try:
            found[task] = Diagnosis.model_validate_json((trial / DIAGNOSIS_FILE).read_text())
        except (OSError, ValueError) as e:              # passed check.py, yet not a Diagnosis
            log(f"report: left out the diagnosis of {task}: {e}")
    return found


def _buckets(diagnoses: Mapping[str, Diagnosis]) -> dict[Bucket, dict[str, Entry]]:
    """Entries under their ids, <task>#<n>, by bucket; an entry with several owners is in each
    one's bucket. Buckets are sorted, the model's first."""
    buckets: dict[Bucket, dict[str, Entry]] = {}
    for task, diagnosis in sorted(diagnoses.items()):
        for number, entry in enumerate(diagnosis.entries, 1):
            for owner in entry.owners:
                bucket = Bucket(entry.side, owner, entry.category, entry.subcategory)
                buckets.setdefault(bucket, {})[f"{task}#{number}"] = entry
    return {bucket: buckets[bucket] for bucket in
            sorted(buckets, key=lambda b: (b.side != "model", b.owner, b.category, b.subcategory))}


def _terms(bucket: Bucket) -> dict[str, str]:
    """What the prompts say of a bucket."""
    return {"skill": prompts.SKILL[bucket.side],
            "owner": f"the {bucket.side} {bucket.owner}",
            "category": bucket.category, "subcategory": bucket.subcategory,
            "mistakes": "common mistakes" if bucket.side == "model" else "problem"}


def _entry_text(entry_id: str, entry: Entry, features: str) -> str:
    return (f"[{entry_id}] {entry.kind}; the task: {features}\n"
            f"finding: {entry.finding}\nprinciple: {entry.principle}\n"
            f"conditions: {entry.conditions}")


def _traced(skills: list[Skill], members: Mapping[str, list[str]]) -> list[Skill]:
    """The skills with their members, ids given to the model, replaced by the entry ids they
    stand for; ids it made up are dropped, and so is a skill left with none."""
    traced = []
    for skill in skills:
        ids = sorted({entry for member in skill.members for entry in members.get(member, [])})
        if ids:
            traced.append(skill.model_copy(update={"members": ids}))
    return traced


async def _induce(llm: StructuredLLM, bucket: Bucket, entries: Mapping[str, Entry],
                  features: Mapping[str, str]) -> list[Skill]:
    """The bucket's skills: an induction per BATCH entries, then for a split bucket a merge of
    every candidate, with members traced back to entry ids. A skill left with no member is
    dropped; a candidate the merge left out is kept."""
    ids = list(entries)
    candidates: list[Skill] = []
    for start in range(0, len(ids), BATCH):
        batch = {i: entries[i] for i in ids[start:start + BATCH]}
        text = "\n\n".join(_entry_text(i, entry, features[i.rsplit("#", 1)[0]])
                           for i, entry in batch.items())
        made = await llm.complete(prompts.INDUCE.format(**_terms(bucket), entries=text), Skills,
                                  system=prompts.SYSTEM)
        candidates += _traced(made.skills, {i: [i] for i in batch})
    if len(ids) <= BATCH:
        return candidates
    named = {f"c{n}": skill for n, skill in enumerate(candidates, 1)}
    text = "\n\n".join(f"[{i}] {skill.name}: {skill.description}\n{skill.body}"
                       for i, skill in named.items())
    merged = await llm.complete(prompts.MERGE.format(**_terms(bucket), candidates=text), Skills,
                                system=prompts.SYSTEM)
    used = {member for skill in merged.skills for member in skill.members}
    left = [skill for i, skill in named.items() if i not in used]   # kept as they were
    return _traced(merged.skills, {i: skill.members for i, skill in named.items()}) + left


def _skill_dir(out: Path, bucket: Bucket, skill: Skill, taken: list[Path]) -> Path:
    """skills/<side>/<owner>/<name>: the owner's name made fit for a directory, the skill's made
    a skill name (lowercase letters, digits and hyphens), numbered if a taken directory has it,
    letter case aside."""
    owner = re.sub(r"[^\w.-]+", "-", bucket.owner).strip("-.") or "-"
    name = re.sub(r"[^a-z0-9]+", "-", skill.name.lower()).strip("-")[:60] or "skill"
    used = {path.as_posix().casefold() for path in taken}
    directory, number = out / "skills" / bucket.side / owner / name, 1
    while directory.as_posix().casefold() in used:
        number += 1
        directory = directory.with_name(f"{name}-{number}")
    return directory


def _sources(skill: Skill, diagnoses: Mapping[str, Diagnosis],
             runs: Mapping[str, str]) -> dict[str, list[str]]:
    """Each member's executions, as trial directories of the runs they came from."""
    sources: dict[str, list[str]] = {}
    for member in skill.members:
        task, number = member.rsplit("#", 1)
        paths = []
        for execution in diagnoses[task].entries[int(number) - 1].executions:
            run, harness, attempt = execution.removeprefix(f"{RUNS}/").split("/")
            paths.append(f"{runs.get(run, run)}/harness/{harness}/{task}/{attempt}")
        sources[member] = paths
    return sources


def _skill_md(skill: Skill, name: str, bucket: Bucket, sources: Mapping[str, list[str]]) -> str:
    """SKILL.md: frontmatter with its name, which is its directory's, and the bucket; the body;
    and the members' trial directories."""
    meta = {"name": name, "description": skill.description,
            "metadata": {"side": bucket.side, "owner": bucket.owner,
                         "category": bucket.category, "subcategory": bucket.subcategory}}
    tasks = sorted({member.rsplit("#", 1)[0] for member in sources})
    lines = [f"Entries: {len(sources)}; tasks: {', '.join(tasks)}. Each entry is in its task's "
             f"diagnosis, {DIAGNOSIS}/harness/{ANALYST}/<task>/1/{DIAGNOSIS_FILE}, and rests on "
             "these trial directories:", ""]
    lines += [f"- {member}: {', '.join(paths)}" for member, paths in sources.items()]
    return (f"---\n{yaml.safe_dump(meta, sort_keys=False, allow_unicode=True)}---\n\n"
            f"{skill.body.strip()}\n\n## Sources\n\n" + "\n".join(lines) + "\n")


def _cell(text: str) -> str:
    """text fit for a table cell: on one line, with its pipes escaped."""
    return " ".join(text.split()).replace("|", "\\|")


def _render(diagnoses: Mapping[str, Diagnosis], buckets: Mapping[Bucket, dict[str, Entry]],
            written: list[tuple[Bucket, Skill, Path]], out: Path) -> str:
    """report.md: an overview; per owner, problem counts by category and its skills; then
    hacks."""
    owners = list(dict.fromkeys((bucket.side, bucket.owner) for bucket in buckets))
    by_side = {side: sum(1 for bucket, _, _ in written if bucket.side == side)
               for side in ("model", "harness")}
    lines = ["# Report", "",
             f"Diagnoses that passed the check: {len(diagnoses)}. Skills: {by_side['model']} "
             f"for the model side, {by_side['harness']} for harnesses."]
    for side, owner in owners:
        counts = []
        for bucket, entries in buckets.items():
            problems = [i for i, entry in entries.items() if entry.kind == "problem"]
            if (bucket.side, bucket.owner) == (side, owner) and problems:
                tasks = {i.rsplit("#", 1)[0] for i in problems}
                counts.append(f"| {bucket.category} | {bucket.subcategory} | {len(problems)} "
                              f"| {len(tasks)} |")
        skills = []
        for bucket, skill, path in written:
            if (bucket.side, bucket.owner) == (side, owner):
                tasks = {member.rsplit("#", 1)[0] for member in skill.members}
                skills.append(f"| [{path.parent.name}]({path.relative_to(out).as_posix()}) "
                              f"| {_cell(skill.description)} | {len(tasks)} |")
        lines += ["", f"## {side.capitalize()}: {owner}", ""]
        lines += _table("| Category | Subcategory | Problems | Tasks |", counts, "No problems.")
        lines += [""] + _table("| Skill | Description | Tasks |", skills, "No skills.")
    hacks = [f"| {task} | {path} | {note.hack} | {_cell(note.summary)} |"
             for task, diagnosis in sorted(diagnoses.items())
             for path, note in diagnosis.executions.items() if note.hack != "none"]
    lines += ["", "## Hacks", ""] + _table("| Task | Execution | Hack | Summary |", hacks,
                                           "None found.")
    return "\n".join(lines) + "\n"


def _table(header: str, rows: list[str], empty: str) -> list[str]:
    """A Markdown table of the rows, or the line empty when there are none."""
    if not rows:
        return [empty]
    return [header, "|" + "---|" * (header.count("|") - 1), *rows]
