"""Dataset name -> source -> local directory of task dirs, fetched once into the cache."""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import TypeAdapter

from arktor_bench.config import BENCH_HOME
from arktor_bench.models import ArchiveSource, DatasetSource, HubSource, LocalSource
from arktor_bench.utils.fetch import FetchError, download, extract
from arktor_bench.utils.log import log
from arktor_bench.utils.progress import shared

CACHE = BENCH_HOME / "datasets"
_BUILTIN = Path(__file__).with_name("registry.yaml")
_HUB_ATTEMPTS = 3                  # harbor resumes into the same export dir, so a retry continues


@lru_cache
def builtin_datasets() -> dict[str, DatasetSource]:
    data = yaml.safe_load(_BUILTIN.read_text(encoding="utf-8"))
    return TypeAdapter(dict[str, DatasetSource]).validate_python(data)


def resolve(name: str, user: Mapping[str, DatasetSource]) -> DatasetSource:
    source = builtin_datasets().get(name) or user.get(name)
    if source is None:
        known = ", ".join(sorted({*builtin_datasets(), *user}))
        raise ValueError(f"unknown dataset '{name}' (known: {known}); "
                         "register your own under `datasets:` in arktor-bench.yaml")
    return source


def fetch(name: str, source: DatasetSource) -> Path:
    """The local dir holding the dataset's task dirs; remote sources download on first use."""
    if isinstance(source, LocalSource):
        if not source.path.is_dir():
            raise ValueError(f"dataset '{name}': {source.path} is not a directory")
        return source.path
    dest = CACHE / f"{name}@{source.version}"
    if not dest.is_dir():                         # only a finished fetch is renamed into place
        partial = dest.with_name(dest.name + ".partial")
        log(f"fetch: {dest.name} not in cache, downloading -> {dest}")
        if isinstance(source, HubSource):
            _fetch_hub(source, partial)
        else:
            _fetch_archive(source, partial)
        partial.rename(dest)
    root = dest / source.subdir
    if not root.is_dir():
        raise ValueError(f"dataset '{name}': '{source.subdir}' not found under {dest}")
    return root


def _fetch_hub(source: HubSource, partial: Path) -> None:
    harbor = shutil.which("harbor")
    if harbor is None:
        raise SystemExit("harbor CLI not found; install it with `uv tool install harbor`")
    cmd = [harbor, "download", source.harbor, "-o", str(partial)]
    for attempt in range(1, _HUB_ATTEMPTS + 1):
        if subprocess.run(cmd, check=False).returncode == 0:   # harbor shows its own progress
            return
        log(f"fetch: harbor download failed (attempt {attempt}/{_HUB_ATTEMPTS})")
    raise SystemExit(f"harbor download {source.harbor} failed; rerun to resume into {partial}")


def _fetch_archive(source: ArchiveSource, partial: Path) -> None:
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    archive = partial.with_name(partial.name + ".download")
    try:
        with shared("download"):
            digest = download(source.url, archive)
        if digest != source.sha256:
            raise SystemExit(f"sha256 mismatch for {source.url}: "
                             f"expected {source.sha256}, got {digest}")
        extract(archive, partial)
    except FetchError as e:
        raise SystemExit(str(e)) from e
    finally:
        archive.unlink(missing_ok=True)
