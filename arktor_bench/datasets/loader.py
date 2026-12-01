"""Load a dataset by name: resolve its source, fetch it, parse every task dir."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from arktor_bench.datasets.registry import fetch, resolve
from arktor_bench.datasets.task_dir import UnsupportedTask, is_task_dir, load_task
from arktor_bench.models import DatasetSource, TaskSpec


@dataclass(frozen=True)
class Dataset:
    name: str
    version: str | None                          # hub revision / archive sha256[:12]; None = local
    root: Path
    tasks: list[TaskSpec]
    skipped: dict[str, str] = field(default_factory=dict)   # task id -> unsupported feature
    invalid: dict[str, str] = field(default_factory=dict)   # task id -> error

    @property
    def ref(self) -> str:
        return f"{self.name}@{self.version}" if self.version else self.name

    def select(self, ids: list[str] | None = None, sample: int | None = None) -> list[TaskSpec]:
        """All tasks, the named ones in the given order, or a deterministic sample of N."""
        if ids and sample is not None:
            raise ValueError("pass either task ids or a sample size, not both")
        if ids:
            duplicates = sorted({i for i in ids if ids.count(i) > 1})
            if duplicates:
                raise ValueError(f"duplicate task ids: {duplicates}")
            by_id = {t.id: t for t in self.tasks}
            bad = [f"{i} ({self._why_unavailable(i)})" for i in ids if i not in by_id]
            if bad:
                raise ValueError(f"dataset '{self.ref}': cannot select {', '.join(bad)}")
            return [by_id[i] for i in ids]
        if sample is not None:
            if sample < 1:
                raise ValueError("sample must be >= 1")
            return sorted(self.tasks, key=_sample_key)[:sample]   # N is a prefix of N+1
        return list(self.tasks)

    def _why_unavailable(self, task_id: str) -> str:
        if task_id in self.skipped:
            return f"skipped: {self.skipped[task_id]}"
        if task_id in self.invalid:
            return f"invalid: {self.invalid[task_id]}"
        return "not in dataset"


def _sample_key(task: TaskSpec) -> str:
    return hashlib.sha1(task.id.encode(), usedforsecurity=False).hexdigest()


def load_dataset(name: str, user: Mapping[str, DatasetSource] | None = None) -> Dataset:
    source = resolve(name, user or {})
    root = fetch(name, source)
    tasks: list[TaskSpec] = []
    skipped: dict[str, str] = {}
    invalid: dict[str, str] = {}
    for d in sorted(p for p in root.iterdir() if is_task_dir(p)):
        try:
            tasks.append(load_task(d))
        except UnsupportedTask as e:
            skipped[d.name] = str(e)
        except ValueError as e:
            invalid[d.name] = str(e)
    if not (tasks or skipped or invalid):
        raise ValueError(f"dataset '{name}': no task dirs (with task.toml) under {root}")
    return Dataset(name, source.version, root, tasks, skipped, invalid)
