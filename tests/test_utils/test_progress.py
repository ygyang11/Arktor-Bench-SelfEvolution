from __future__ import annotations

import asyncio
import io
import re

import pytest
from rich.console import Console

from arktor_bench.utils.progress import Progress, duration, shared, status, transferred


def _shown(progress: Progress) -> list[str]:
    """The live view as it would be drawn now."""
    console = Console(file=io.StringIO(), width=120)
    console.print(progress._render())
    return [line.strip() for line in console.file.getvalue().splitlines()]


@pytest.fixture(autouse=True)
def _clear_terminal_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    monkeypatch.delenv("TTY_COMPATIBLE", raising=False)


@pytest.mark.parametrize(("seconds", "expected"), [
    (0, "0s"),
    (41.9, "41s"),
    (521, "8m41s"),
    (3720, "1h02m"),
])
def test_duration(seconds: float, expected: str) -> None:
    assert duration(seconds) == expected


def test_reports_outside_a_run_do_nothing(capsys: pytest.CaptureFixture[str]) -> None:
    status("agent")
    with shared("download"):
        transferred(10, 100)
    assert capsys.readouterr().out == ""                 # not a terminal: the caller says it


async def test_the_view_follows_trials_into_their_tasks_and_threads() -> None:
    with Progress(3, done=1) as progress, progress.trial("codex t1 #1"):
        await asyncio.create_task(asyncio.to_thread(status, "agent"))
        with shared("pull org/img:1"):
            await asyncio.to_thread(transferred, 5_000_000, 10_000_000)
            assert _shown(progress) == ["pull org/img:1  5.0 MB / 10.0 MB  0s",
                                        "codex t1 #1  agent  0s",
                                        "1/3 done, 1 running"]
        assert _shown(progress) == ["codex t1 #1  agent  0s", "1/3 done, 1 running"]


def test_not_on_a_terminal_each_event_is_a_line(capsys: pytest.CaptureFixture[str]) -> None:
    with Progress(2) as progress:
        with progress.trial("codex t1 #1"):
            status("agent")                              # a phase is not an event
            with shared("pull org/img:1"):
                pass
        progress.finished("codex t1 #1: completed, reward 1.0 (3s)")
    lines = [re.sub(r"^\d\d:\d\d:\d\d ", "", line) for line in capsys.readouterr().out.splitlines()]
    assert lines == ["codex t1 #1: started", "pull org/img:1: started",
                     "pull org/img:1: ended after 0s",
                     "[1/2] codex t1 #1: completed, reward 1.0 (3s)"]
