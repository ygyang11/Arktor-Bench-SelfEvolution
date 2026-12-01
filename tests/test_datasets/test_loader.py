from __future__ import annotations

from pathlib import Path

import pytest

from arktor_bench.datasets.loader import Dataset, load_dataset
from arktor_bench.models import LocalSource


def _write(root: Path, name: str, *, compose: bool = False, instruction: bool = True) -> None:
    d = root / name
    (d / "tests").mkdir(parents=True)
    (d / "environment").mkdir()
    (d / "task.toml").write_text("")
    (d / "tests" / "test.sh").write_text("exit 0")
    (d / "environment" / "Dockerfile").write_text("FROM python:3.12-slim")
    if instruction:
        (d / "instruction.md").write_text(f"task {name}")
    if compose:
        (d / "environment" / "docker-compose.yaml").write_text("services: {}")


def _local(root: Path) -> dict[str, LocalSource]:
    return {"mine": LocalSource(path=root)}


@pytest.fixture
def ds(tmp_path: Path) -> Dataset:
    for i in range(1, 6):
        _write(tmp_path, f"t{i}")
    _write(tmp_path, "multi", compose=True)
    _write(tmp_path, "broken", instruction=False)
    (tmp_path / "notes").mkdir()                           # no task.toml: not a task dir
    return load_dataset("mine", _local(tmp_path))


def test_load_splits_tasks_skipped_and_invalid(ds: Dataset, tmp_path: Path) -> None:
    assert [t.id for t in ds.tasks] == ["t1", "t2", "t3", "t4", "t5"]
    assert ds.skipped == {"multi": "compose"}
    assert ds.invalid == {"broken": "missing instruction.md"}
    assert (ds.ref, ds.root) == ("mine", tmp_path.resolve())


def test_select_by_ids_keeps_their_order(ds: Dataset) -> None:
    assert [t.id for t in ds.select(["t3", "t1"])] == ["t3", "t1"]


def test_select_says_why_an_id_is_unavailable(ds: Dataset) -> None:
    with pytest.raises(ValueError, match=r"cannot select nope \(not in dataset\), "
                                         r"multi \(skipped: compose\), "
                                         r"broken \(invalid: missing instruction.md\)$"):
        ds.select(["nope", "multi", "broken", "t1"])


def test_select_rejects_duplicate_ids(ds: Dataset) -> None:
    with pytest.raises(ValueError, match=r"duplicate task ids: \['t1'\]"):
        ds.select(["t1", "t2", "t1"])


def test_sample_is_deterministic_and_nested(ds: Dataset) -> None:
    three = [t.id for t in ds.select(sample=3)]
    assert three == [t.id for t in ds.select(sample=3)]
    assert [t.id for t in ds.select(sample=2)] == three[:2]
    assert len(ds.select(sample=99)) == 5


def test_select_takes_ids_or_a_sample_not_both(ds: Dataset) -> None:
    with pytest.raises(ValueError, match="not both"):
        ds.select(["t1"], sample=1)


def test_empty_dir_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no task dirs"):
        load_dataset("mine", _local(tmp_path))


def test_fixture_task_loads(tmp_pack: Path) -> None:
    ds = load_dataset("mine", _local(tmp_pack))
    assert [t.id for t in ds.tasks] == ["T001_min"]
    assert not (ds.skipped or ds.invalid)
