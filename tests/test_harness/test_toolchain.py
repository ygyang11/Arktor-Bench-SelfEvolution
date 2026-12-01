from __future__ import annotations

import hashlib
import os
import tarfile
from pathlib import Path

import pytest

from arktor_bench.harness.toolchain import Binary, Bundle, Package, Release, fetch
from arktor_bench.models.result import RunAborted


@pytest.mark.parametrize(("version", "arch", "message"), [
    (None, "amd64", "no version configured"),
    ("1.0", "s390x", "no toolchain for architecture s390x"),
])
async def test_fetch_aborts_before_touching_the_cache(monkeypatch: pytest.MonkeyPatch,
                                                      tmp_path: Path, version: str | None,
                                                      arch: str, message: str) -> None:
    monkeypatch.setattr("arktor_bench.harness.toolchain.CACHE", tmp_path / "cache")
    with pytest.raises(RunAborted, match=message):
        await fetch("x", Package(exe="x", requirement="x=={version}"), version, arch)
    assert not (tmp_path / "cache").exists()


async def test_fetch_installs_a_binary_only_if_its_sha256_matches(monkeypatch: pytest.MonkeyPatch,
                                                                  tmp_path: Path) -> None:
    monkeypatch.setattr("arktor_bench.harness.toolchain.CACHE", tmp_path / "cache")
    (tmp_path / "tool").write_text("#!/bin/sh\n")
    archive = tmp_path / "tool.tar.gz"
    with tarfile.open(archive, "w:gz") as tf:
        tf.add(tmp_path / "tool", arcname="pkg/tool")

    def tool(sha256: str) -> Binary:
        return Binary(exe="tool", release=lambda version, arch: Release(
            archive.as_uri(), sha256, member="pkg/tool"))

    with pytest.raises(RunAborted, match="sha256 mismatch"):
        await fetch("bad", tool("0" * 64), "1.0", "amd64")
    assert not (tmp_path / "cache" / "bad@1.0-amd64").exists()
    dest = await fetch("good", tool(hashlib.sha256(archive.read_bytes()).hexdigest()), "1.0",
                       "amd64")
    assert (dest / "bin" / "tool").read_text() == "#!/bin/sh\n"
    assert os.access(dest / "bin" / "tool", os.X_OK)



async def test_fetch_unpacks_a_bundle_whole(monkeypatch: pytest.MonkeyPatch,
                                            tmp_path: Path) -> None:
    monkeypatch.setattr("arktor_bench.harness.toolchain.CACHE", tmp_path / "cache")
    for name in ("tool", "helper"):
        (tmp_path / name).write_text("#!/bin/sh\n")
        (tmp_path / name).chmod(0o755)
    archive = tmp_path / "bundle.tar.gz"
    with tarfile.open(archive, "w:gz") as tf:
        tf.add(tmp_path / "tool", arcname="bin/tool")
        tf.add(tmp_path / "helper", arcname="bin/helper")
    sha256 = hashlib.sha256(archive.read_bytes()).hexdigest()
    bundle = Bundle(exe="tool", release=lambda version, arch: Release(archive.as_uri(), sha256))
    dest = await fetch("b", bundle, "1.0", "arm64")
    assert dest.name == "b@1.0-arm64-package"                # apart from a lone binary's
    assert sorted(p.name for p in (dest / "bin").iterdir()) == ["helper", "tool"]
    assert os.access(dest / "bin" / "helper", os.X_OK)
    empty = Bundle(exe="other", release=lambda version, arch: Release(archive.as_uri(), sha256))
    with pytest.raises(RunAborted, match="has no bin/other"):
        await fetch("e", empty, "1.0", "arm64")

def test_a_package_s_cache_name_changes_with_what_it_installs() -> None:
    plain = Package(exe="x", requirement="x=={version}")
    pinned = Package(exe="x", requirement="x=={version}", with_requirements=("y==2",))
    assert plain.key("1.0", "amd64").startswith("1.0-amd64-")
    assert len({plain.key("1.0", "amd64"), pinned.key("1.0", "amd64"),
                plain.key("1.0", "arm64")}) == 3
    binary = Binary(exe="x", release=lambda version, arch: Release("file:///x", "0" * 64))
    assert binary.key("1.0", "amd64") == "1.0-amd64"
