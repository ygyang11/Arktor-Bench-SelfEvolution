from __future__ import annotations

from pathlib import Path

import pytest

from arktor_bench.models.result import PhaseError
from arktor_bench.trial.verify import read_reward


@pytest.mark.parametrize(("files", "expected"), [
    ({"reward.txt": " 0.5\n"}, 0.5),
    ({"reward.json": '{"score": 1}'}, 1.0),
    ({"reward.json": '{"a": 0.2, "reward": 0.7}', "reward.txt": "0"}, 0.7),
])
def test_read_reward(tmp_path: Path, files: dict[str, str], expected: float) -> None:
    for name, text in files.items():
        (tmp_path / name).write_text(text)
    assert read_reward(tmp_path) == expected


@pytest.mark.parametrize(("files", "kind"), [
    ({}, "reward_missing"),
    ({"reward.txt": "pass"}, "reward_invalid"),
    ({"reward.json": '{"a": true}'}, "reward_invalid"),
    ({"reward.json": '{"a": NaN}'}, "reward_invalid"),
    ({"reward.json": "[1]"}, "reward_invalid"),
    ({"reward.json": '{"a": 1, "b": 0}'}, "reward_ambiguous"),
])
def test_read_reward_rejects(tmp_path: Path, files: dict[str, str], kind: str) -> None:
    for name, text in files.items():
        (tmp_path / name).write_text(text)
    with pytest.raises(PhaseError) as e:
        read_reward(tmp_path)
    assert e.value.kind == kind
