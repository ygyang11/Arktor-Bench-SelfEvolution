"""Host files: a directory's content hash, writing a file whole, and how a task script runs."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path


def tree_hash(root: Path) -> str:
    """A short hash of every file under root: its path, exec bit and content."""
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        executable = path.stat().st_mode & 0o111 != 0
        digest.update(f"{path.relative_to(root).as_posix()}\0{executable:d}\0".encode())
        with path.open("rb") as f:
            digest.update(hashlib.file_digest(f, "sha256").digest())
    return digest.hexdigest()[:12]


def write_atomic(path: Path, text: str) -> None:
    """Write text to path through a temporary file, so a reader never sees half of it."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def script_command(script: Path, path: str) -> list[str]:
    """The command that runs a task script at path in the container as Harbor does: by its #!
    line, or with bash if it has none, as Harbor's bash -c falls back to. script is the host
    copy; if it cannot be read, the script runs directly."""
    try:
        with script.open("rb") as f:
            shebang = f.read(2) == b"#!"
    except OSError:
        shebang = True
    return [path] if shebang else ["bash", path]
