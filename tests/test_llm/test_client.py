from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import anthropic
import httpx
import pytest
from openai import AuthenticationError
from pydantic import BaseModel, ValidationInfo, model_validator

from arktor_bench.config import AnalysisConfig
from arktor_bench.llm import FatalLLMError, StructuredLLM


class _Out(BaseModel):
    n: int
    model_config = {"extra": "forbid"}


class _Ctx(BaseModel):
    n: int
    model_config = {"extra": "forbid"}

    @model_validator(mode="after")
    def _v(self, info: ValidationInfo) -> _Ctx:
        want = (info.context or {}).get("want")
        if want is not None and self.n != want:
            raise ValueError(f"n must be {want}")
        return self


def _resp(content: str) -> SimpleNamespace:
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


class _FakeCompletions:
    def __init__(self, scripted: list[Any]) -> None:
        self._scripted = scripted
        self.calls: list[list[dict[str, str]]] = []

    async def create(self, *, model: str, messages: Any, response_format: Any) -> SimpleNamespace:
        self.calls.append([dict(m) for m in messages])
        item = self._scripted[min(len(self.calls) - 1, len(self._scripted) - 1)]
        if isinstance(item, Exception):
            raise item
        return _resp(item)


def _wire(llm: StructuredLLM, comp: _FakeCompletions) -> None:
    llm._client.chat.completions.create = comp.create      # type: ignore[union-attr, method-assign]


def _ep() -> AnalysisConfig:
    return AnalysisConfig(model="m", base_url="http://x", api_key="k")


class _FakeMessages:
    """Anthropic's messages API: the system prompt comes apart from the messages."""

    def __init__(self, scripted: list[Any]) -> None:
        self._scripted = scripted
        self.calls: list[dict[str, Any]] = []

    async def create(self, **request: Any) -> SimpleNamespace:
        self.calls.append(request)
        item = self._scripted[min(len(self.calls) - 1, len(self._scripted) - 1)]
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(content=[SimpleNamespace(type="thinking", thinking="hm"),
                                        SimpleNamespace(type="text", text=item)])


def _anthropic(scripted: list[Any]) -> tuple[StructuredLLM, _FakeMessages]:
    llm = StructuredLLM(_ep().model_copy(update={"provider": "anthropic"}), max_retries=0)
    messages = _FakeMessages(scripted)
    llm._client.messages.create = messages.create          # type: ignore[union-attr, method-assign]
    return llm, messages


async def test_returns_validated_model() -> None:
    llm = StructuredLLM(_ep())
    comp = _FakeCompletions(['{"n": 7}'])
    _wire(llm, comp)
    out = await llm.complete("p", _Out)
    assert out.n == 7
    assert len(comp.calls) == 1


async def test_validation_error_triggers_repair_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    import arktor_bench.llm.client as client_mod

    async def _noop(_seconds: float) -> None:
        return None

    monkeypatch.setattr(client_mod.asyncio, "sleep", _noop)
    llm = StructuredLLM(_ep())
    comp = _FakeCompletions(['{"n": "bad"}', '{"n": 5}'])
    _wire(llm, comp)
    out = await llm.complete("p", _Out)
    assert out.n == 5
    assert len(comp.calls) == 2                          # repaired on the second call
    assert any(m["role"] == "assistant" for m in comp.calls[1])  # prior answer fed back


async def test_passes_context_to_validator() -> None:
    llm = StructuredLLM(_ep(), max_retries=0)
    _wire(llm, _FakeCompletions(['{"n": 5}']))
    assert (await llm.complete("p", _Ctx, context={"want": 5})).n == 5

    llm2 = StructuredLLM(_ep(), max_retries=0)
    _wire(llm2, _FakeCompletions(['{"n": 5}']))
    with pytest.raises(RuntimeError):                    # context constraint kept failing -> exhausted
        await llm2.complete("p", _Ctx, context={"want": 6})


async def test_fatal_4xx_raises_without_retry() -> None:
    err = AuthenticationError(
        "nope", response=httpx.Response(401, request=httpx.Request("POST", "http://x")), body=None)
    llm = StructuredLLM(_ep())
    comp = _FakeCompletions([err])
    _wire(llm, comp)
    with pytest.raises(FatalLLMError):
        await llm.complete("p", _Out)
    assert len(comp.calls) == 1                          # fatal -> no retry


async def test_anthropic_gets_the_system_prompt_apart() -> None:
    llm, messages = _anthropic(['{"n": 3}'])
    assert (await llm.complete("p", _Out, system="be brief")).n == 3
    [request] = messages.calls
    assert (request["model"], request["system"], [m["role"] for m in request["messages"]]) == (
        "m", "be brief", ["user"])
    assert request["max_tokens"] > 0


async def test_anthropic_auth_failure_is_fatal() -> None:
    err = anthropic.AuthenticationError(
        "nope", response=httpx.Response(401, request=httpx.Request("POST", "http://x")), body=None)
    llm, messages = _anthropic([err])
    with pytest.raises(FatalLLMError):
        await llm.complete("p", _Out)
    assert len(messages.calls) == 1


async def test_an_empty_reply_is_asked_again(monkeypatch: pytest.MonkeyPatch) -> None:
    import arktor_bench.llm.client as client_mod

    async def _noop(_seconds: float) -> None:
        return None

    monkeypatch.setattr(client_mod.asyncio, "sleep", _noop)
    llm = StructuredLLM(_ep())
    comp = _FakeCompletions([SimpleNamespace(choices=[]), '{"n": 2}'])

    async def create(**request: Any) -> SimpleNamespace:
        comp.calls.append(request["messages"])
        item = comp._scripted[len(comp.calls) - 1]
        return item if isinstance(item, SimpleNamespace) else _resp(item)

    llm._client.chat.completions.create = create            # type: ignore[union-attr, method-assign]
    assert (await llm.complete("p", _Out)).n == 2
    assert [m["role"] for m in comp.calls[1]] == ["user"]   # no empty answer fed back


async def test_a_request_the_api_refuses_stops_the_call() -> None:
    err = anthropic.BadRequestError(
        "too long", response=httpx.Response(400, request=httpx.Request("POST", "http://x")),
        body=None)
    llm, messages = _anthropic([err])
    with pytest.raises(RuntimeError, match="too long"):
        await llm.complete("p", _Out)
    assert len(messages.calls) == 1