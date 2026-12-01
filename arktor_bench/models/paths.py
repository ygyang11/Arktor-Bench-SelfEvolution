from __future__ import annotations

from pathlib import Path
from typing import Annotated

from pydantic import AfterValidator, ValidationInfo


def _resolve(v: Path, info: ValidationInfo) -> Path:
    """Relative host paths in arktor-bench.yaml resolve against that file's directory."""
    base = Path((info.context or {}).get("config_dir", "."))
    return (base / v.expanduser()).resolve()


HostPath = Annotated[Path, AfterValidator(_resolve)]
