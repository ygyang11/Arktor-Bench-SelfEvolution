from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator

from arktor_bench.models.dataset import DATASET_NAME, DatasetSource
from arktor_bench.models.paths import HostPath

BENCH_HOME = Path.home() / ".arktor-bench"

ARKTOR_SDK_FAMILY = "arktor_sdk"
_ARKTOR_SDK_PREFIX = f"{ARKTOR_SDK_FAMILY}."
_METHOD_NAME = re.compile(r"^[a-z][a-z0-9_]*$")
# a host name, or .domain for a domain and its subdomains, or *.domain for its subdomains alone
_HOST = re.compile(r"(\*\.|\.)?[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*")


class ModelEndpoint(BaseModel):
    model: str
    base_url: str
    api_key: str = ""
    model_config = {"extra": "forbid"}


class HarnessInvocation(BaseModel):
    model: str = ""
    version: str | None = None                                    # None: the built-in one
    args: list[str] = Field(default_factory=list)                 # appended to the command
    env_vars: dict[str, str] = Field(default_factory=dict)        # ${VAR}, ${VAR:-d} from host
    files: dict[str, HostPath] = Field(default_factory=dict)      # container (~/ = $HOME) <- host
    mounts: dict[str, HostPath] = Field(default_factory=dict)     # container <- host, read-only
    command: list[str] = Field(default_factory=list)              # arktor_sdk methods only
    record_file: str | None = None      # arktor_sdk methods only: ~/ path given RecordingHooks
    allowed_hosts: list[str] = Field(default_factory=list)   # also reachable in no-network tasks
    model_config = {"extra": "forbid"}

    @field_validator("allowed_hosts")
    @classmethod
    def validate_allowed_hosts(cls, hosts: list[str]) -> list[str]:
        for host in hosts:
            if _HOST.fullmatch(host) is None:
                raise ValueError(f"invalid allowed host '{host}'; expected a name, .domain "
                                 "or *.domain")
        return hosts


class HarnessConfigs(BaseModel):
    arktor: HarnessInvocation | None = None
    codex: HarnessInvocation | None = None
    claude_code: HarnessInvocation | None = None
    mini_swe_agent: HarnessInvocation | None = None
    arktor_sdk: dict[str, HarnessInvocation] = Field(default_factory=dict)
    model_config = {"extra": "forbid"}

    @field_validator("arktor", "codex", "claude_code", "mini_swe_agent")
    @classmethod
    def validate_builtin(cls, inv: HarnessInvocation | None) -> HarnessInvocation | None:
        if inv is not None and (inv.command or inv.record_file is not None):
            raise ValueError("`command` and `record_file` are only for arktor_sdk methods")
        return inv

    @field_validator("arktor_sdk")
    @classmethod
    def validate_arktor_sdk(
        cls,
        methods: dict[str, HarnessInvocation],
    ) -> dict[str, HarnessInvocation]:
        for method, inv in methods.items():
            if _METHOD_NAME.fullmatch(method) is None:
                raise ValueError(f"invalid arktor_sdk method name '{method}'")
            if not inv.command or any(not arg.strip() for arg in inv.command):
                raise ValueError(
                    f"arktor_sdk method '{method}' requires a non-empty command argv"
                )
            record = inv.record_file or ""
            if not record.startswith("~/") or ".." in PurePosixPath(record).parts:
                raise ValueError(
                    f"arktor_sdk method '{method}' requires record_file, a path under ~/"
                )
        return methods

    @staticmethod
    def arktor_sdk_method(name: str) -> str | None:
        if name != ARKTOR_SDK_FAMILY and not name.startswith(_ARKTOR_SDK_PREFIX):
            return None
        method = name.removeprefix(_ARKTOR_SDK_PREFIX)
        if name == ARKTOR_SDK_FAMILY or _METHOD_NAME.fullmatch(method) is None:
            raise ValueError(
                f"invalid harness name '{name}'; expected arktor_sdk.<method> "
                "with a [a-z0-9_] name"
            )
        return method

    def invocation(self, name: str) -> HarnessInvocation:
        method = self.arktor_sdk_method(name)
        inv = self.arktor_sdk.get(method) if method is not None else getattr(self, name, None)
        if inv is None:
            raise SystemExit(f"harness '{name}' not configured in arktor-bench.yaml")
        return inv


class RunConfig(BaseModel):
    """How run executes trials."""

    concurrency: int = Field(default=3, ge=1)     # trials at once
    retries: int = Field(default=2, ge=0)         # reruns of a trial ended by a RERUN status
    remove_images: bool = False                   # delete a task's images after its trials
    judge: ModelEndpoint | None = None            # OpenAI-compatible, for LLM judges in tests
    model_config = {"extra": "forbid"}


class AnalysisConfig(ModelEndpoint):
    """The model diagnose runs Bench's own arktor on, and report calls."""

    provider: Literal["openai", "anthropic"] = "openai"   # the API base_url speaks
    arktor: HostPath | None = None                # your arktor.yaml, for arktor's other settings
    concurrency: int = Field(default=4, ge=1)     # tasks diagnosed, or report calls, at once


class BenchConfig(BaseModel):
    harness: HarnessConfigs = Field(default_factory=HarnessConfigs)
    datasets: dict[str, DatasetSource] = Field(default_factory=dict)
    run: RunConfig = Field(default_factory=RunConfig)
    analysis: AnalysisConfig | None = None        # needed by diagnose and report only
    model_config = {"extra": "forbid"}

    @field_validator("datasets")
    @classmethod
    def validate_datasets(cls, datasets: dict[str, DatasetSource]) -> dict[str, DatasetSource]:
        from arktor_bench.datasets.registry import builtin_datasets  # lazy: registry imports config
        for name in datasets:
            if DATASET_NAME.fullmatch(name) is None:
                raise ValueError(f"invalid dataset name '{name}'; expected [a-z0-9][a-z0-9._-]*")
            if name in builtin_datasets():
                raise ValueError(f"dataset '{name}' is built in; register yours under another name")
        return datasets

    def harness_invocation(self, name: str) -> HarnessInvocation:
        return self.harness.invocation(name)

    def require_analysis(self) -> AnalysisConfig:
        """analysis, or an exit saying that diagnose and report need it."""
        if self.analysis is None:
            raise SystemExit("diagnose and report need `analysis` in arktor-bench.yaml")
        return self.analysis

    @classmethod
    def load(cls) -> BenchConfig:
        path = Path("arktor-bench.yaml")
        if not path.is_file():
            path = BENCH_HOME / "arktor-bench.yaml"
        if not path.is_file():
            raise SystemExit(
                f"no arktor-bench.yaml in cwd or {BENCH_HOME}; "
                "copy arktor-bench.example.yaml and fill it in"
            )
        try:
            data = yaml.safe_load(path.read_text()) or {}
        except yaml.YAMLError as e:
            raise ValueError(f"{path}: invalid yaml: {e}") from e
        # relative host paths resolve against the config file, wherever it was found
        return cls.model_validate(data, context={"config_dir": path.resolve().parent})


@lru_cache
def get_config() -> BenchConfig:
    return BenchConfig.load()
