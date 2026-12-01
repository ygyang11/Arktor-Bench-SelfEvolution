from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

Network = Literal["public", "no-network"]

DEFAULT_BUILD_TIMEOUT_SEC = 600.0


class EnvironmentSpec(BaseModel):
    """A container to start: a prebuilt image, or a directory whose Dockerfile is built."""

    image: str | None = None                      # [environment].docker_image
    build_context: Path | None = None             # environment/ (agent) or tests/ (verifier)
    build_timeout_sec: float = DEFAULT_BUILD_TIMEOUT_SEC   # for pulling or building the image
    workdir: str | None = None                    # None = the image's WORKDIR
    cpus: float | None = None
    memory_mb: int | None = None
    gpus: int = 0
    env_vars: dict[str, str] = Field(default_factory=dict)   # values may use ${VAR}, ${VAR:-d}
    # container <- host, read-only; only on the tasks Bench makes, never from task.toml
    mounts: dict[str, Path] = Field(default_factory=dict)
    model_config = {"extra": "forbid"}

    @model_validator(mode="after")
    def _check_one_source(self) -> EnvironmentSpec:
        if (self.image is None) == (self.build_context is None):
            raise ValueError("environment needs exactly one of image / build_context")
        return self


class AgentSpec(BaseModel):
    timeout_sec: float | None = None              # None = the bench default
    network: Network = "public"
    user: str | None = None                       # None = the image's USER
    model_config = {"extra": "forbid"}


class Collect(BaseModel):
    """Run in the agent container after the agent ends, to turn non-file state into files."""

    command: str
    timeout_sec: float = 60.0
    user: str | None = None
    model_config = {"extra": "forbid"}


class VerifierSpec(BaseModel):
    """Runs tests/test.sh, then reads /logs/verifier/reward.json, else reward.txt."""

    timeout_sec: float = 600.0
    network: Network = "public"
    user: str | None = None
    env_vars: dict[str, str] = Field(default_factory=dict)
    environment: EnvironmentSpec | None = None    # set = a separate container owning /tests
    collect: list[Collect] = Field(default_factory=list)
    model_config = {"extra": "forbid"}


class Artifact(BaseModel):
    source: str                                   # absolute path in the agent container
    exclude: list[str] = Field(default_factory=list)
    model_config = {"extra": "forbid"}


class TaskSpec(BaseModel):
    id: str                                       # the task directory name
    dir: Path
    instruction: str
    environment: EnvironmentSpec
    agent: AgentSpec = Field(default_factory=AgentSpec)
    verifier: VerifierSpec = Field(default_factory=VerifierSpec)
    artifacts: list[Artifact] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    model_config = {"extra": "forbid"}
