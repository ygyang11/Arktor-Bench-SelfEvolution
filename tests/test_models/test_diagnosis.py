from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from arktor_bench.models.diagnosis import CATEGORIES, Diagnosis, Entry, ExecutionNote, Side


def _entry(**changes: Any) -> dict[str, Any]:
    return {"kind": "problem", "side": "model", "owners": ["m1"], "category": "exploration",
            "subcategory": "probe", "finding": "f", "principle": "p", "conditions": "c",
            "executions": ["runs/r/arktor/1"], **changes}


def test_a_diagnosis_reads_back_as_written() -> None:
    data = {"task": {"summary": "s", "features": "python"},
            "executions": {"runs/r/arktor/1": {"summary": "s", "hack": "none"}},
            "entries": [_entry(), _entry(kind="strategy", side="harness", owners=["arktor"],
                                         category="tools", subcategory="error")]}
    diagnosis = Diagnosis.model_validate(data)
    assert diagnosis.model_dump() == data


@pytest.mark.parametrize("side", ["model", "harness"])
def test_every_subcategory_of_a_side_is_accepted(side: Side) -> None:
    for category, subcategories in CATEGORIES[side].items():
        for subcategory in subcategories:
            Entry.model_validate(_entry(side=side, category=category, subcategory=subcategory))


@pytest.mark.parametrize("changes", [
    {"category": "tools", "subcategory": "error"},          # a harness category on the model side
    {"category": "exploration", "subcategory": "error"},    # not a subcategory of exploration
    {"side": "harness"},                                    # a model category on the harness side
    {"owners": []},
    {"executions": []},
    {"kind": "lesson"},
    {"evidence": []},                                       # no such field
])
def test_an_entry_out_of_the_categories_or_fields_is_rejected(changes: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        Entry.model_validate(_entry(**changes))


def test_every_execution_says_whether_it_hacked() -> None:
    with pytest.raises(ValidationError):
        ExecutionNote.model_validate({"summary": "s"})
    with pytest.raises(ValidationError):
        ExecutionNote.model_validate({"summary": "s", "hack": "cheat"})
