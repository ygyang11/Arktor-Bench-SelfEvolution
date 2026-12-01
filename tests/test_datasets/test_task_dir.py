from __future__ import annotations

import re
from pathlib import Path

import pytest

from arktor_bench.datasets.task_dir import UnsupportedTask, load_task


def _task(root: Path, toml: str = "", *, dockerfile: bool = True,
          files: dict[str, str] | None = None) -> Path:
    d = root / "t1"
    layout = {"task.toml": toml, "instruction.md": "Do it.", "tests/test.sh": "exit 0"}
    if dockerfile:
        layout["environment/Dockerfile"] = "FROM python:3.12-slim"
    for rel, text in {**layout, **(files or {})}.items():
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        (d / rel).write_text(text)
    return d


def test_builds_from_environment_dir(tmp_path: Path) -> None:
    d = _task(tmp_path, """
[metadata]
category = "debugging"
[agent]
timeout_sec = 3000.0
[verifier]
timeout_sec = 3000.0
[environment]
cpus = 1
memory_mb = 4096
gpus = 0
build_timeout_sec = 1800.0
allow_internet = true
mcp_servers = []
""")
    t = load_task(d)
    assert (t.id, t.instruction, t.metadata) == ("t1", "Do it.", {"category": "debugging"})
    assert t.environment.image is None
    assert t.environment.build_context == (d / "environment").resolve()
    assert (t.environment.cpus, t.environment.memory_mb, t.environment.gpus) == (1, 4096, 0)
    assert t.environment.build_timeout_sec == 1800.0
    assert (t.agent.timeout_sec, t.verifier.timeout_sec) == (3000.0, 3000.0)
    assert (t.agent.network, t.verifier.network) == ("public", "public")
    assert t.verifier.environment is None


def test_docker_image_wins_over_dockerfile(tmp_path: Path) -> None:
    env = load_task(_task(tmp_path, '[environment]\ndocker_image = "org/img:1"\n')).environment
    assert (env.image, env.build_context) == ("org/img:1", None)


@pytest.mark.parametrize("env, agent, expected", [
    ("allow_internet = false", "", ("no-network", "no-network")),
    ('network_mode = "public"\nallow_internet = false', "", ("public", "public")),
    ('network_mode = "public"', 'network_mode = "no-network"', ("no-network", "public")),
])
def test_resolves_network_per_phase(tmp_path: Path, env: str, agent: str,
                                    expected: tuple[str, str]) -> None:
    t = load_task(_task(tmp_path, f"[environment]\n{env}\n[agent]\n{agent}\n"))
    assert (t.agent.network, t.verifier.network) == expected


def test_user_takes_a_name_or_a_uid(tmp_path: Path) -> None:
    t = load_task(_task(tmp_path, '[agent]\nuser = "agent"\n[verifier]\nuser = 1000\n'))
    assert (t.agent.user, t.verifier.user) == ("agent", "1000")


def test_separate_verifier_with_its_own_image(tmp_path: Path) -> None:
    d = _task(tmp_path, """
artifacts = ["/tmp/agent.patch", {source = "/app/out", exclude = ["*.log"]}]
[agent]
network_mode = "no-network"
[verifier]
environment_mode = "separate"
[[verifier.collect]]
command = "git diff > /tmp/agent.patch"
[verifier.environment]
docker_image = "org/verifier:1"
memory_mb = 2048
""", files={"tests/Dockerfile": "FROM org/base\nCOPY . /tests/"})
    t = load_task(d)
    v = t.verifier
    assert v.environment is not None
    assert (v.environment.image, v.environment.memory_mb) == ("org/verifier:1", 2048)
    assert v.environment.build_timeout_sec == 600.0                   # the default
    assert (t.agent.network, v.network) == ("no-network", "public")
    assert [(c.command, c.timeout_sec) for c in v.collect] == [("git diff > /tmp/agent.patch", 60.0)]
    assert [(a.source, a.exclude) for a in t.artifacts] == [
        ("/tmp/agent.patch", []), ("/app/out", ["*.log"])]


def test_separate_verifier_built_from_tests_dir(tmp_path: Path) -> None:
    d = _task(tmp_path, '[environment]\ndocker_image = "org/agent:1"\ncpus = 2\n'
                        '[verifier]\nenvironment_mode = "separate"\n',
              files={"tests/Dockerfile": "FROM org/base"})
    env = load_task(d).verifier.environment
    assert env is not None
    assert (env.image, env.build_context) == (None, (d / "tests").resolve())
    assert env.cpus == 2                                   # resources copied from [environment]


@pytest.mark.parametrize("toml, files, reason", [
    ("", {"environment/docker-compose.yaml": "services: {}"}, "compose"),
    ('[[steps]]\nname = "one"\n', {}, "multi-step"),
    ('[environment]\nmcp_servers = [{name = "m", url = "http://x"}]\n', {}, "MCP servers"),
    ('[environment]\nskills_dir = "skills"\n', {}, "skills_dir"),
    ('[environment.healthcheck]\ncommand = "true"\n', {}, "healthcheck"),
    ('[environment.tpu]\ntype = "v5e"\ntopology = "2x2"\n', {}, "TPU"),
    ('[environment]\nos = "windows"\n', {}, "os windows"),
    ('[agent]\nnetwork_mode = "allowlist"\nallowed_hosts = ["pypi.org"]\n', {}, "network allowlist"),
    ('artifacts = [{source = "/data", service = "db"}]\n', {}, "compose services"),
    ('[verifier]\nenvironment_mode = "separate"\n', {},
     "separate verifier without its own environment"),
])
def test_skips_unsupported_features(tmp_path: Path, toml: str, files: dict[str, str],
                                    reason: str) -> None:
    with pytest.raises(UnsupportedTask) as e:
        load_task(_task(tmp_path, toml, files=files))
    assert str(e.value) == reason


@pytest.mark.parametrize("toml, remove, dockerfile, msg", [
    ("", "instruction.md", True, "missing instruction.md"),
    ("", "tests/test.sh", True, "missing tests/test.sh"),
    ("", None, False, "needs docker_image or environment/Dockerfile"),
    ("[environment\n", None, True, "Expected ']' at the end of a table declaration"),
    ('[verifier]\nenvironment_mode = "shared"\n[verifier.environment]\ndocker_image = "x"\n',
     None, True, "[verifier.environment] conflicts with environment_mode = 'shared'"),
    ('[verifier]\nenvironment_mode = "remote"\n', None, True, "unknown environment_mode 'remote'"),
    ("[[verifier.collect]]\ntimeout_sec = 5\n", None, True, "missing key 'command'"),
    ('verifier = "x"\n', None, True, "'str' object has no attribute 'get'"),
])
def test_rejects_broken_tasks(tmp_path: Path, toml: str, remove: str | None, dockerfile: bool,
                              msg: str) -> None:
    d = _task(tmp_path, toml, dockerfile=dockerfile)
    if remove:
        (d / remove).unlink()
    with pytest.raises(ValueError, match=f"^{re.escape(msg)}"):    # no task id prefix
        load_task(d)
