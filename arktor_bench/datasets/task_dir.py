"""One Harbor-format task directory -> TaskSpec."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

from arktor_bench.models import (
    DEFAULT_BUILD_TIMEOUT_SEC,
    AgentSpec,
    Artifact,
    Collect,
    EnvironmentSpec,
    TaskSpec,
    VerifierSpec,
)

Table = dict[str, Any]

_COMPOSE = ("docker-compose.yaml", "docker-compose.yml")
_ENV_FEATURES = {                                 # [environment] keys Bench does not implement
    "mcp_servers": "MCP servers",
    "skills_dir": "skills_dir",
    "healthcheck": "healthcheck",
    "tpu": "TPU",
}


class UnsupportedTask(Exception):
    """The task uses a feature Bench does not support. The message names it."""


def is_task_dir(path: Path) -> bool:
    return (path / "task.toml").is_file()


def load_task(task_dir: Path) -> TaskSpec:
    """Raises UnsupportedTask (skip the task) or ValueError (broken); messages omit the task id."""
    try:
        cfg = tomllib.loads((task_dir / "task.toml").read_text(encoding="utf-8"))
        _check_supported(cfg, task_dir)
        return _task(cfg, task_dir)
    except KeyError as e:
        raise ValueError(f"missing key {e}") from e
    except (TypeError, AttributeError) as e:   # a wrong value type, e.g. a string for a table
        raise ValueError(str(e)) from e


def _check_supported(cfg: Table, task_dir: Path) -> None:
    env, verifier = cfg.get("environment", {}), cfg.get("verifier", {})
    envs = [env, verifier.get("environment") or {}]
    if any((task_dir / d / f).is_file() for d in ("environment", "tests") for f in _COMPOSE):
        raise UnsupportedTask("compose")
    if cfg.get("steps"):
        raise UnsupportedTask("multi-step")
    for conf in envs:
        for key, label in _ENV_FEATURES.items():
            if conf.get(key):
                raise UnsupportedTask(label)
        if conf.get("os", "linux").lower() != "linux":        # linux or windows, any letter case
            raise UnsupportedTask(f"os {conf['os']}")
    if any(p.get("network_mode") == "allowlist" or p.get("allowed_hosts")
           for p in [*envs, cfg.get("agent", {}), verifier]):
        raise UnsupportedTask("network allowlist")
    scoped = [a for a in cfg.get("artifacts", []) if isinstance(a, dict)]
    scoped += verifier.get("collect", [])
    if any(entry.get("service") not in (None, "main") for entry in scoped):
        raise UnsupportedTask("compose services")


def _task(cfg: Table, task_dir: Path) -> TaskSpec:
    instruction = task_dir / "instruction.md"
    if not instruction.is_file():
        raise ValueError("missing instruction.md")
    if not (task_dir / "tests" / "test.sh").is_file():
        raise ValueError("missing tests/test.sh")
    env, agent = cfg.get("environment", {}), cfg.get("agent", {})
    return TaskSpec(
        id=task_dir.name,
        dir=task_dir.resolve(),
        instruction=instruction.read_text(encoding="utf-8"),
        environment=_environment(env, task_dir / "environment"),
        agent=AgentSpec(
            timeout_sec=agent.get("timeout_sec"),
            network=agent.get("network_mode") or _baseline(env),
            user=_user(agent),
        ),
        verifier=_verifier(cfg.get("verifier", {}), env, task_dir),
        artifacts=[_artifact(a) for a in cfg.get("artifacts", [])],
        metadata=cfg.get("metadata", {}),
    )


def _environment(env: Table, build_dir: Path) -> EnvironmentSpec:
    image = env.get("docker_image")               # wins over a Dockerfile
    if not image and not (build_dir / "Dockerfile").is_file():
        raise ValueError(f"needs docker_image or {build_dir.name}/Dockerfile")
    return EnvironmentSpec(
        image=image or None,
        build_context=None if image else build_dir.resolve(),
        build_timeout_sec=env.get("build_timeout_sec", DEFAULT_BUILD_TIMEOUT_SEC),
        workdir=env.get("workdir"),
        cpus=env.get("cpus"),
        memory_mb=env.get("memory_mb"),
        gpus=env.get("gpus") or 0,
        env_vars=env.get("env", {}),
    )


def _verifier(v: Table, env: Table, task_dir: Path) -> VerifierSpec:
    own = v.get("environment")
    mode = v.get("environment_mode") or ("separate" if own is not None else "shared")
    if mode not in ("shared", "separate"):
        raise ValueError(f"unknown environment_mode '{mode}'")
    if mode == "shared" and own is not None:
        raise ValueError("[verifier.environment] conflicts with environment_mode = 'shared'")
    environment: EnvironmentSpec | None = None
    baseline = _baseline(env)
    if mode == "separate":                        # own image > tests/Dockerfile > (copy: skipped)
        conf = own if own is not None else env
        tests = task_dir / "tests"
        if not (own or {}).get("docker_image"):
            if not (tests / "Dockerfile").is_file():
                raise UnsupportedTask("separate verifier without its own environment")
            conf = {**conf, "docker_image": None}
        environment = _environment(conf, tests)
        baseline = _baseline(conf)
    return VerifierSpec(
        timeout_sec=v.get("timeout_sec", 600.0),
        network=v.get("network_mode") or baseline,
        user=_user(v),
        env_vars=v.get("env", {}),
        environment=environment,
        collect=[Collect(command=c["command"], timeout_sec=c.get("timeout_sec", 60.0),
                         user=_user(c)) for c in v.get("collect", [])],
    )


def _baseline(env: Table) -> str:
    """An environment's network; the deprecated allow_internet counts only without network_mode."""
    if env.get("network_mode"):
        return str(env["network_mode"])
    return "no-network" if env.get("allow_internet") is False else "public"


def _user(table: Table) -> str | None:
    user = table.get("user")
    return None if user is None else str(user)    # a user name or a uid


def _artifact(entry: str | Table) -> Artifact:
    if isinstance(entry, str):
        return Artifact(source=entry)
    return Artifact(source=entry["source"], exclude=entry.get("exclude", []))
