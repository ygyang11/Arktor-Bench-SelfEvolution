from __future__ import annotations

import sys
import traceback
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from datetime import datetime
from pathlib import Path
from typing import TextIO

_trial_file: ContextVar[TextIO | None] = ContextVar("trial_file", default=None)


def log(msg: str) -> None:
    """A flushed stdout line — stays real-time even when output is redirected to a file."""
    print(msg, flush=True)


def bar_disabled() -> bool:
    """Progress bars only make sense on a TTY; suppress them when piped / backgrounded."""
    return not sys.stderr.isatty()


def trace(msg: str, *, exc_info: bool = False) -> None:
    """A line in the running trial's trial.log, with the current traceback if asked.
    Outside a trial it is dropped."""
    file = _trial_file.get()
    if file is None or file.closed:        # closed: a cleanup outlived its trial
        return
    if exc_info:
        msg = f"{msg}\n{traceback.format_exc().rstrip()}"
    with suppress(OSError):                # e.g. a full disk: logging never fails the work itself
        file.write(f"{datetime.now().isoformat(sep=' ', timespec='milliseconds')} {msg}\n")


@contextmanager
def trial_log(path: Path) -> Iterator[None]:
    """Send trace lines to this file while the block runs, including from tasks it starts."""
    with path.open("a", encoding="utf-8", buffering=1) as file:   # line-buffered: kept on a kill
        token = _trial_file.set(file)
        try:
            yield
        finally:
            _trial_file.reset(token)
