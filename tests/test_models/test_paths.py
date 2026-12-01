from __future__ import annotations

from pathlib import Path

from pydantic import TypeAdapter

from arktor_bench.models import HostPath

_HOST_PATH: TypeAdapter[Path] = TypeAdapter(HostPath)


def test_host_paths_resolve_against_the_config_dir(tmp_path: Path) -> None:
    def resolved(path: str) -> Path:
        return _HOST_PATH.validate_python(path, context={"config_dir": tmp_path})

    assert resolved("packs/test") == (tmp_path / "packs" / "test").resolve()
    assert resolved("~/data") == (Path.home() / "data").resolve()
    assert resolved("/abs/dir") == Path("/abs/dir").resolve()
    assert _HOST_PATH.validate_python("x") == Path("x").resolve()    # no config dir: the cwd
