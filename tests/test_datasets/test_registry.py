from __future__ import annotations

import hashlib
import http.client
import shutil
import subprocess
import urllib.error
from pathlib import Path

import pytest

from arktor_bench.datasets import registry
from arktor_bench.datasets.registry import builtin_datasets, fetch, resolve
from arktor_bench.models import ArchiveSource, DatasetSource, HubSource, LocalSource
from arktor_bench.models.dataset import DATASET_NAME


@pytest.fixture(autouse=True)
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "cache"
    monkeypatch.setattr(registry, "CACHE", path)
    return path


def _archive(tmp_path: Path, fmt: str) -> tuple[Path, str]:
    """An archive holding pkg/tasks/T1/{task.toml,run.sh (executable)}, with its sha256."""
    src = tmp_path / "src" / "pkg" / "tasks" / "T1"
    src.mkdir(parents=True)
    (src / "task.toml").write_text("")
    (src / "run.sh").write_text("")
    (src / "run.sh").chmod(0o755)
    path = Path(shutil.make_archive(str(tmp_path / "arc"), fmt, tmp_path / "src"))
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def test_builtin_names_are_valid_and_pinned() -> None:
    table = builtin_datasets()
    assert {"swe-verified", "swe-pro-v1", "swe-pro-v2", "tb-2.1", "tb-4"} <= set(table)
    for name, source in table.items():
        assert DATASET_NAME.fullmatch(name), name
        assert not isinstance(source, LocalSource) and source.version is not None


def test_resolve_checks_builtin_then_user() -> None:
    user: dict[str, DatasetSource] = {"mine": LocalSource(path=Path("."))}
    assert resolve("mine", user) is user["mine"]
    assert isinstance(resolve("swe-verified", user), HubSource)
    with pytest.raises(ValueError, match="unknown dataset 'nope'.*mine"):
        resolve("nope", user)


@pytest.mark.parametrize("fmt", ["zip", "gztar"])
def test_fetch_archive_verifies_and_caches(
    tmp_path: Path, cache: Path, capsys: pytest.CaptureFixture[str], fmt: str,
) -> None:
    path, digest = _archive(tmp_path, fmt)
    source = ArchiveSource(url=path.as_uri(), sha256=digest, subdir="pkg/tasks")
    root = fetch("demo", source)
    assert root == cache / f"demo@{digest[:12]}" / "pkg" / "tasks"
    assert (root / "T1" / "task.toml").is_file()
    assert (root / "T1" / "run.sh").stat().st_mode & 0o111 == 0o111   # +x survives extraction
    assert f"fetch: demo@{digest[:12]} not in cache" in capsys.readouterr().out
    path.unlink()                                          # cached: no second download
    assert fetch("demo", source) == root
    assert capsys.readouterr().out == ""                   # a cache hit is silent


def test_fetch_archive_rejects_a_wrong_sha256(tmp_path: Path, cache: Path) -> None:
    path, digest = _archive(tmp_path, "zip")
    with pytest.raises(SystemExit, match=f"sha256 mismatch.*got {digest}"):
        fetch("demo", ArchiveSource(url=path.as_uri(), sha256="0" * 64))
    assert not (cache / f"demo@{'0' * 12}").exists()


@pytest.mark.parametrize("error", [urllib.error.URLError("refused"), TimeoutError("timed out"),
                                   http.client.IncompleteRead(b"")])
def test_fetch_archive_turns_transport_errors_into_an_exit(
    monkeypatch: pytest.MonkeyPatch, cache: Path, error: Exception,
) -> None:
    def fail(url: str, timeout: float) -> None:
        raise error

    monkeypatch.setattr("arktor_bench.utils.fetch.urllib.request.urlopen", fail)
    with pytest.raises(SystemExit, match="download https://x/a.zip failed"):
        fetch("demo", ArchiveSource(url="https://x/a.zip", sha256="0" * 64))
    assert not (cache / f"demo@{'0' * 12}").exists()


def test_fetch_hub_retries_into_the_same_export_dir(
    monkeypatch: pytest.MonkeyPatch, cache: Path,
) -> None:
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], check: bool) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        if len(calls) == 1:                                # first attempt drops mid-way
            return subprocess.CompletedProcess(cmd, 1)
        task = Path(cmd[cmd.index("-o") + 1]) / "name" / "T1"
        task.mkdir(parents=True)
        (task / "task.toml").write_text("")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(registry.shutil, "which", lambda _: "/usr/bin/harbor")
    monkeypatch.setattr(registry.subprocess, "run", fake_run)
    assert fetch("demo", HubSource(harbor="org/name@3")) == cache / "demo@3" / "name"
    assert len(calls) == 2 and calls[0] == calls[1]


def test_fetch_hub_needs_the_harbor_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(registry.shutil, "which", lambda _: None)
    with pytest.raises(SystemExit, match="uv tool install harbor"):
        fetch("demo", HubSource(harbor="org/name@3"))


def test_fetch_local_needs_a_directory(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not a directory"):
        fetch("mine", LocalSource(path=tmp_path / "missing"))
