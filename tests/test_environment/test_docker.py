from __future__ import annotations

from pathlib import Path

import pytest

from arktor_bench.environment.docker import (
    DockerError,
    container_name,
    docker,
    env_file,
    safe_name,
)
from arktor_bench.utils.log import trial_log


def test_safe_name() -> None:
    assert safe_name("Django__django-11099") == "django-django-11099"
    assert safe_name("a._b") == "a-b"
    assert safe_name("--") == "x"
    assert len(safe_name("a" * 300)) == 128


def test_container_name_is_fresh_each_time() -> None:
    first, second = container_name("Django__django-11099"), container_name("Django__django-11099")
    assert first.startswith("arktor-bench-django-django-11099-") and len(first.rsplit("-", 1)[1]) == 8
    assert first != second


def test_env_file() -> None:
    with env_file({"A": "1", "B": "x=y"}) as args:
        path = Path(args[1])
        assert args[0] == "--env-file"
        assert path.read_text() == "A=1\nB=x=y\n"
        assert path.stat().st_mode & 0o077 == 0
    assert not path.exists()
    with env_file({}) as args:
        assert args == []
    for bad in ({"A=B": "c"}, {"#A": "1"}, {"": "1"}):
        with pytest.raises(ValueError, match="invalid environment variable name"), env_file(bad):
            pass
    for value in ("1\n2", "1\r"):
        with pytest.raises(ValueError, match="A has a line break") as error, env_file({"A": value}):
            pass
        assert value not in str(error.value)


@pytest.mark.docker
async def test_docker_records_output_and_errors(tmp_path: Path) -> None:
    with trial_log(tmp_path / "trial.log"):
        assert await docker("version", "--format", "{{.Client.Version}}")
        with pytest.raises(DockerError, match="No such image"):
            await docker("image", "inspect", "arktor-bench/no-such-image:x")
    text = (tmp_path / "trial.log").read_text()
    assert "$ docker version --format" in text
    assert "No such image" in text
