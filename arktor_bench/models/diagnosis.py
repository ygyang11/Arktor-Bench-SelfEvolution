"""diagnosis.json: what the analyst finds in one task's executions, and the categories its
findings are attributed to."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

Side = Literal["model", "harness"]
Kind = Literal["problem", "strategy"]
Hack = Literal["none", "leak", "tamper", "gaming"]

# Each side's categories and their subcategories.
CATEGORIES: dict[Side, dict[str, tuple[str, ...]]] = {
    "model": {
        "understanding": ("requirement", "constraint"),
        "exploration": ("locate", "probe"),
        "analysis": ("interpret", "cause", "knowledge"),
        "execution": ("correctness", "completeness", "preservation"),
        "verification": ("check", "assess"),
        "control": ("plan", "adapt", "finish"),
    },
    "harness": {
        "instructions": ("missing", "misleading"),
        "tools": ("surface", "schema", "success", "error"),
        "context": ("compaction", "budget", "state"),
        "loop": ("termination", "recovery", "orchestration"),
    },
}


class TaskNote(BaseModel):
    summary: str                    # the task and where its difficulty lies
    features: str                   # what kind of task it is
    model_config = {"extra": "forbid"}


class ExecutionNote(BaseModel):
    summary: str                    # what it did and how it ended; with a hack, how
    hack: Hack
    model_config = {"extra": "forbid"}


class Entry(BaseModel):
    kind: Kind
    side: Side
    owners: list[str] = Field(min_length=1)       # the models, or harnesses, it is about
    category: str
    subcategory: str
    finding: str                    # what happened, and what shows it
    principle: str                  # the rule to carry over: when, what, why
    conditions: str                 # where it applies, and where not
    executions: list[str] = Field(min_length=1)   # the executions it rests on, by path
    model_config = {"extra": "forbid"}

    @model_validator(mode="after")
    def _check_category(self) -> Entry:
        """The category and subcategory are the side's."""
        subcategories = CATEGORIES[self.side].get(self.category)
        if subcategories is None:
            raise ValueError(f"'{self.category}' is not a {self.side} category")
        if self.subcategory not in subcategories:
            raise ValueError(f"'{self.subcategory}' is not a subcategory of {self.category}")
        return self


class Diagnosis(BaseModel):
    task: TaskNote
    executions: dict[str, ExecutionNote]          # by path, runs/<run>/<harness>/<attempt>
    entries: list[Entry]
    model_config = {"extra": "forbid"}
