from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

import arktor_bench.config as config
from arktor_bench.config import BenchConfig, HarnessConfigs, HarnessInvocation
from arktor_bench.models import LocalSource


def test_load_rejects_unknown_field() -> None:
    with pytest.raises(ValidationError):
        BenchConfig(bogus=1)


def test_missing_harness_exits() -> None:
    cfg = BenchConfig(harness=HarnessConfigs(arktor=HarnessInvocation(model="m")))
    assert cfg.harness_invocation("arktor").model == "m"
    with pytest.raises(SystemExit):
        cfg.harness_invocation("codex")


def test_resolves_arktor_sdk_method_config() -> None:
    cfg = BenchConfig(harness={
        "arktor_sdk": {
            "comagent": {
                "command": ["python", "-m", "baselines.comagent"],
                "record_file": "~/.comagent/record.jsonl",
                "model": "m",
            },
        },
    })
    inv = cfg.harness_invocation("arktor_sdk.comagent")
    assert inv.command == ["python", "-m", "baselines.comagent"]
    assert (inv.record_file, inv.model) == ("~/.comagent/record.jsonl", "m")


@pytest.mark.parametrize("command", [[], ["python", ""]])
def test_arktor_sdk_method_requires_command(command: list[str]) -> None:
    with pytest.raises(ValidationError, match="requires a non-empty command argv"):
        BenchConfig(harness={"arktor_sdk": {"comagent": {"command": command}}})


@pytest.mark.parametrize("record_file", [None, "/abs/record.jsonl", "~/../record.jsonl"])
def test_arktor_sdk_method_requires_a_record_file_under_home(record_file: str | None) -> None:
    with pytest.raises(ValidationError, match="requires record_file, a path under ~/"):
        BenchConfig(harness={"arktor_sdk": {"comagent": {"command": ["python"],
                                                  "record_file": record_file}}})


@pytest.mark.parametrize("name", ["arktor", "codex", "claude_code", "mini_swe_agent"])
@pytest.mark.parametrize("field", [{"command": ["x"]}, {"record_file": "~/r.jsonl"}])
def test_command_and_record_file_are_only_for_arktor_sdk(name: str, field: dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match="only for arktor_sdk methods"):
        BenchConfig(harness={name: field})


def test_harness_fields_drop_backend_image_and_env() -> None:
    for field in ("backend", "image", "env"):
        with pytest.raises(ValidationError, match="Extra inputs"):
            HarnessInvocation.model_validate({field: "x"})


def test_missing_arktor_sdk_method_exits() -> None:
    cfg = BenchConfig(harness={"arktor_sdk": {}})
    with pytest.raises(SystemExit, match="arktor_sdk.comagent"):
        cfg.harness_invocation("arktor_sdk.comagent")


@pytest.mark.parametrize("name", [
    "arktor_sdk",
    "arktor_sdk.",
    "arktor_sdk.a.b",
    "arktor_sdk../x",
])
def test_rejects_invalid_arktor_sdk_runtime_name(name: str) -> None:
    cfg = BenchConfig()
    with pytest.raises(ValueError, match="invalid harness name"):
        cfg.harness_invocation(name)


def test_rejects_invalid_arktor_sdk_config_key() -> None:
    with pytest.raises(ValidationError, match="invalid arktor_sdk method name"):
        BenchConfig(harness={
            "arktor_sdk": {
                "ComAgent": {"command": ["python", "-m", "baselines.comagent"]},
            },
        })


@pytest.mark.parametrize("name, expected", [
    ("arktor_sdk.comagent", "comagent"),
    ("arktor_sdk.llm_cot", "llm_cot"),
    ("arktor", None),
    ("unknown", None),
])
def test_parses_arktor_sdk_method_name(name: str, expected: str | None) -> None:
    assert HarnessConfigs.arktor_sdk_method(name) == expected


def test_run_and_analysis_settings_have_their_own_sections() -> None:
    cfg = BenchConfig()
    assert (cfg.run.concurrency, cfg.run.retries, cfg.run.remove_images, cfg.run.judge) == (
        3, 2, False, None)
    with pytest.raises(SystemExit, match="need `analysis`"):
        cfg.require_analysis()
    analysis = BenchConfig(analysis={"model": "m", "base_url": "http://x"}).require_analysis()
    assert (analysis.provider, analysis.model, analysis.api_key, analysis.arktor,
            analysis.concurrency) == ("openai", "m", "", None, 4)


@pytest.mark.parametrize("data", [
    {"judge": {"model": "j", "base_url": "http://x"}}, {"docker_concurrency": 3}, {"wall_s": 1800},
    {"run": {"concurrency": 0}}, {"run": {"retries": -1}},
    {"analysis": {"model": "m", "base_url": "http://x", "concurrency": 0}},
    {"analysis": {"model": "m", "base_url": "http://x", "provider": "azure"}},
])
def test_rejects_old_and_out_of_range_settings(data: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        BenchConfig.model_validate(data)


def test_allowed_hosts_are_names_or_domains() -> None:
    hosts = ["relay.example.com", ".example.org", "*.example.net", "10.0.0.5"]
    assert HarnessInvocation(allowed_hosts=hosts).allowed_hosts == hosts
    for bad in ("https://relay.example.com", "relay.example.com:443", "a b", "*"):
        with pytest.raises(ValidationError, match="invalid allowed host"):
            HarnessInvocation(allowed_hosts=[bad])


@pytest.mark.parametrize("name, match", [
    ("swe-verified", "is built in"),
    ("My_Set", "invalid dataset name"),
])
def test_datasets_reject_builtin_and_bad_names(name: str, match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        BenchConfig(datasets={name: {"path": "."}})


def test_host_paths_resolve_against_the_config_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    (home / "arktor-bench.yaml").write_text(
        "harness: {codex: {files: {/root/a.json: a.json}, mounts: {/opt/src: src}}}\n"
        "datasets: {smoke: {path: packs/test}}\n"
        "analysis: {model: m, base_url: 'http://x', arktor: judge.yaml}\n")
    monkeypatch.setattr(config, "BENCH_HOME", home)
    monkeypatch.chdir(tmp_path)                            # no ./arktor-bench.yaml here
    cfg = BenchConfig.load()
    source = cfg.datasets["smoke"]
    assert isinstance(source, LocalSource)
    assert source.path == home.resolve() / "packs" / "test"
    codex = cfg.harness_invocation("codex")
    assert codex.files == {"/root/a.json": home.resolve() / "a.json"}
    assert codex.mounts == {"/opt/src": home.resolve() / "src"}
    assert cfg.require_analysis().arktor == home.resolve() / "judge.yaml"
