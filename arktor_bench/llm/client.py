from __future__ import annotations

import asyncio
import json
import random
from types import TracebackType
from typing import TypeVar

import anthropic
import openai
from pydantic import BaseModel, ValidationError

from arktor_bench.config import AnalysisConfig

T = TypeVar("T", bound=BaseModel)

_RETRYABLE = (openai.APIConnectionError, openai.RateLimitError, openai.InternalServerError,
              anthropic.APIConnectionError, anthropic.RateLimitError,
              anthropic.InternalServerError)   # timeouts and overload are among these
_FATAL = (openai.AuthenticationError, openai.PermissionDeniedError, openai.NotFoundError,
          anthropic.AuthenticationError, anthropic.PermissionDeniedError,
          anthropic.NotFoundError)
_MAX_TOKENS = 32000                     # the reply's limit, which Anthropic's API requires


class FatalLLMError(RuntimeError):
    """A config/auth error that recurs identically for every call — abort the
    whole run rather than contain it per cell"""


class StructuredLLM:
    """Replies validated into a model, from the configured provider's API."""

    def __init__(self, config: AnalysisConfig, *, max_retries: int = 4,
                 timeout: float = 180.0) -> None:
        self._ep = config
        self._max_retries = max_retries
        self._client: openai.AsyncOpenAI | anthropic.AsyncAnthropic
        if config.provider == "anthropic":
            self._client = anthropic.AsyncAnthropic(
                base_url=config.base_url, api_key=config.api_key or "-", timeout=timeout,
                max_retries=0)
        else:
            self._client = openai.AsyncOpenAI(
                base_url=config.base_url, api_key=config.api_key or "-", timeout=timeout,
                max_retries=0)

    async def __aenter__(self) -> StructuredLLM:
        return self

    async def __aexit__(self, exc_type: type[BaseException] | None,
                        exc: BaseException | None, tb: TracebackType | None) -> None:
        await self._client.close()

    async def complete(self, prompt: str, out: type[T], *, system: str | None = None,
                       context: dict[str, object] | None = None) -> T:
        schema = json.dumps(out.model_json_schema(), ensure_ascii=False)
        msgs: list[dict[str, str]] = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": (
            f"{prompt}\n\n"
            "Respond with a single JSON object that conforms exactly to the JSON Schema "
            "below: include every required field, give each value the specified type and "
            "keep it within any stated constraint (enum, minimum, maximum), and add no "
            "fields beyond the schema. Output only the raw JSON object — no explanation, "
            f"no markdown, no code fences.\n\nJSON Schema:\n{schema}"
        )})
        last: Exception | None = None
        for attempt in range(self._max_retries + 1):
            content = ""
            try:
                content = await self._send(msgs)
                return out.model_validate_json(content, context=context)
            except _FATAL as e:
                raise FatalLLMError(f"{self._ep.base_url} ({self._ep.model}): {e}") from e
            except _RETRYABLE as e:
                last = e
            except (openai.APIError, anthropic.APIError) as e:    # a request it will not take
                raise RuntimeError(f"{self._ep.base_url} ({self._ep.model}): {e}") from e
            except ValidationError as e:
                last = e
                if content.strip():                    # an empty reply is simply asked again
                    msgs.append({"role": "assistant", "content": content})
                    msgs.append({"role": "user", "content": (
                        f"Your previous response failed schema validation:\n{e}\n\n"
                        "Return the corrected, complete JSON object: fix exactly the reported "
                        "problems, keep every other field unchanged, and output only the raw "
                        "JSON — no explanation, no markdown, no code fences."
                    )})
            if attempt < self._max_retries:
                await asyncio.sleep(min(2 ** attempt, 30) + random.uniform(0, 1))
        raise RuntimeError(
            f"structured completion failed after {self._max_retries + 1} attempts "
            f"(model={self._ep.model}): {last}"
        )

    async def _send(self, messages: list[dict[str, str]]) -> str:
        """One request; the reply's text. Anthropic's API takes the system message apart."""
        if isinstance(self._client, anthropic.AsyncAnthropic):
            system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
            reply = await self._client.messages.create(
                model=self._ep.model, max_tokens=_MAX_TOKENS, system=system or anthropic.omit,
                messages=[m for m in messages if m["role"] != "system"],  # type: ignore[misc]
            )
            return "".join(block.text for block in reply.content if block.type == "text")
        resp = await self._client.chat.completions.create(  # type: ignore[call-overload]
            model=self._ep.model, messages=messages, response_format={"type": "json_object"},
        )
        return (resp.choices[0].message.content or "") if resp.choices else ""
