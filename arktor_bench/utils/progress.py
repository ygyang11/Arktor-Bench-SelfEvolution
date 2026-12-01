"""Terminal progress. A run shows its running trials and the shared work they wait on, such as
pulling an image; outside a run, shared work such as a download shows its own line.

Code at any layer reports through status, shared and transferred, which find the active view
the way trace finds the trial's log.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from datetime import datetime

from rich.console import Console, Group
from rich.live import Live
from rich.text import Text

_REFRESH_PER_SECOND = 2

_view: ContextVar[Progress | None] = ContextVar("progress", default=None)
_trial: ContextVar[_Line | None] = ContextVar("progress_trial", default=None)
_shared: ContextVar[_Line | None] = ContextVar("progress_shared", default=None)


def duration(seconds: float) -> str:
    """A duration as 41s, 8m41s or 1h02m."""
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m"


def _size(count: int) -> str:
    return f"{count / 1e6:.1f} MB"


@dataclass
class _Line:
    """A line of the live view: what it is, what it is doing since when, and for a download,
    the bytes done and the total."""

    label: str
    text: str = ""
    since: float = field(default_factory=time.monotonic)
    done: int | None = None
    total: int | None = None

    def render(self) -> Text:
        parts = [self.label, self.text]
        if self.done is not None:
            parts.append(_size(self.done) + (f" / {_size(self.total)}" if self.total else ""))
        parts.append(duration(time.monotonic() - self.since))
        return Text("  " + "  ".join(part for part in parts if part), no_wrap=True,
                    overflow="ellipsis")


class Progress:
    """A run's view: a line per finished trial, and below them, kept up to date, the shared work
    and the running trials with their phase. When the output is not a terminal, a line per event
    instead: a trial starting or finishing, shared work starting or ending."""

    def __init__(self, total: int, *, done: int = 0) -> None:
        self.total = total
        self.done = done
        self._console = Console()
        self._shared: list[_Line] = []
        self._trials: list[_Line] = []
        self._live: Live | None = None
        self._token: Token[Progress | None] | None = None

    def __enter__(self) -> Progress:
        if self._console.is_terminal:
            self._live = Live(console=self._console, get_renderable=self._render,
                              refresh_per_second=_REFRESH_PER_SECOND, transient=True)
            self._live.start()
        self._token = _view.set(self)
        return self

    def __exit__(self, *exc: object) -> None:
        if self._token is not None:
            _view.reset(self._token)
        if self._live is not None:
            self._live.stop()

    @contextmanager
    def trial(self, label: str) -> Iterator[None]:
        """Show a running trial; status() inside the block updates its line."""
        line = _Line(label)
        self._trials.append(line)
        self._event(f"{label}: started")
        token = _trial.set(line)
        try:
            yield
        finally:
            _trial.reset(token)
            self._trials.remove(line)

    def finished(self, line: str) -> None:
        """Print a line above the live view, and count one trial done."""
        self.done += 1
        self.note(line if self._live is not None else f"[{self.done}/{self.total}] {line}")

    def note(self, line: str) -> None:
        """Print a line above the live view."""
        if self._live is not None:
            self._console.print(line, highlight=False, markup=False)
        else:
            print(f"{datetime.now():%H:%M:%S} {line}", flush=True)

    @contextmanager
    def _shared_line(self, line: _Line) -> Iterator[None]:
        self._shared.append(line)
        self._event(f"{line.label}: started")
        try:
            yield
        finally:
            self._shared.remove(line)
            self._event(f"{line.label}: ended after {duration(time.monotonic() - line.since)}")

    def _event(self, text: str) -> None:
        if self._live is None:
            self.note(text)

    def _render(self) -> Group:
        lines = [line.render() for line in [*self._shared, *self._trials]]
        footer = f"  {self.done}/{self.total} done, {len(self._trials)} running"
        return Group(*lines, Text(footer, style="dim"))


def status(text: str) -> None:
    """Show what the current trial is doing, e.g. its phase. Nothing outside a run."""
    line = _trial.get()
    if line is not None and line.text != text:
        line.text, line.since = text, time.monotonic()


@contextmanager
def shared(label: str) -> Iterator[None]:
    """Show work that trials wait on, e.g. pulling an image, while the block runs. Outside a run,
    it gets a line of its own on a terminal."""
    line = _Line(label)
    token = _shared.set(line)
    try:
        view = _view.get()
        if view is not None:
            with view._shared_line(line):
                yield
        else:
            with _alone(line):
                yield
    finally:
        _shared.reset(token)


def transferred(done: int, total: int | None) -> None:
    """Report the bytes done so far in the innermost shared work, e.g. a download inside it."""
    line = _shared.get()
    if line is not None:
        line.done, line.total = done, total


@contextmanager
def _alone(line: _Line) -> Iterator[None]:
    """Shared work outside a run: its line, redrawn on a terminal and left when it ends. Not on
    a terminal, nothing: the caller says what it does."""
    console = Console()
    if not console.is_terminal:
        yield
        return
    with Live(console=console, get_renderable=line.render,
              refresh_per_second=_REFRESH_PER_SECOND):
        yield
