from __future__ import annotations

from pathlib import Path

import pytest

from arktor_bench.datasets.task_dir import is_task_dir, load_task

_PACKS = Path(__file__).resolve().parents[1] / "packs"


def _task_dirs() -> list[Path]:
    return [d for pack in sorted(_PACKS.iterdir()) if pack.is_dir()
            for d in sorted(pack.iterdir()) if is_task_dir(d)]


@pytest.mark.parametrize("task_dir", _task_dirs(), ids=lambda d: d.name)
def test_every_shipped_task_loads(task_dir: Path) -> None:
    load_task(task_dir)                                    # raises on a broken or unsupported task
