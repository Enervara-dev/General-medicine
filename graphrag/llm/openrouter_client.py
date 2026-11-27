
"""
Shared OpenRouter client wrapper.

Provides synchronous, asynchronous, and streaming text generation.
All provider requests use the OpenAI-compatible OpenRouter API.

Only operational metadata is logged. Prompts, responses, images, and
API keys must never be included in usage logs.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
import asyncio
import base64
import logging
import time
from typing import Any, Iterator, Protocol, Sequence, runtime_checkable

from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    OpenAI,
)

from graphrag.config.settings import settings

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "openai/gpt-4o"
DEFAULT_LITE_MODEL = settings.QUERY_ANALYZER_FALLBACK_MODEL


class OpenRouterError(RuntimeError):
    """Sanitized error raised for OpenRouter request failures."""

    def __init__(self, code: str, message: str, *, status_code: int | None = None):
        super().__init__(message)
        self.code = code
        self.status_code = status_code


@runtime_checkable
class MediaLike(Protocol):
    """An object exposing image bytes and their MIME type."""

    @property
    def data(self) -> bytes: ...

    @property
    def mime_type(self) -> str: ...


_client: OpenAI | None = None
_async_client: AsyncOpenAI | None = None


def _get_api_key() -> str:
    key = settings.OPENROUTER_API_KEY
    if not key:
        raise OpenRouterError(
            "MISSING_API_KEY",
            "The language model service is not configured.",
        )
    return key


def get_client() -> OpenAI:
    """Return the shared synchronous OpenRouter client."""
    global _client
    if _client is None:
        _client = OpenAI(
            api_key=_get_api_key(),
            base_url="https://openrouter.ai/api/v1",
            timeout=settings.OPENROUTER_TIMEOUT_SECONDS,
            max_retries=0,
        )
    return _client


def get_async_client() -> AsyncOpenAI:
    """Return the shared asynchronous OpenRouter client."""
    global _async_client
    if _async_client is None:
        _async_client = AsyncOpenAI(
            api_key=_get_api_key(),
            base_url="https://openrouter.ai/api/v1",
            timeout=settings.OPENROUTER_TIMEOUT_SECONDS,
            max_retries=0,
        )
    return _async_client


def _build_messages(
    prompt: str,
    system_instruction: str | None = None,
    media: Sequence[MediaLike] | None = None,
    json_mode: bool = False,
) -> list[dict[str, Any]]:
    """Build OpenAI-compatible chat messages, including optional images."""
    system = system_instruction or ""

    if json_mode and "json" not in (system + prompt).lower():
        system = (system + "\nRespond with valid JSON only.").strip()

    messages: list[dict[str, Any]] = []

    if system:
        messages.append({"role": "system", "content": system})

    if media:
        content: list[dict[str, Any]] = [
            {"type": "text", "text": prompt}
        ]
        for item in media:
            encoded = base64.b64encode(item.data).decode("ascii")
            data_url = f"data:{item.mime_type};base64,{encoded}"
            content.append({
                "type": "image_url",
                "image_url": {"url": data_url},
            })
        messages.append({"role": "user", "content": content})
    else:
        messages.append({"role": "user", "content": prompt})

    return messages


def _response_format(
    json_mode: bool,
    response_schema: Any = None,
) -> dict[str, Any] | None:
    """Translate JSON mode or a supplied schema into OpenAI response format."""
    if response_schema is not None:
        schema = response_schema
        if hasattr(schema, "model_json_schema"):
            schema = schema.model_json_schema()
        elif hasattr(schema, "schema") and callable(schema.schema):
            schema = schema.schema()

        return {
            "type": "json_schema",
            "json_schema": {
                "name": "response",
                "strict": True,
                "schema": schema,
            },
        }

    if json_mode:
        return {"type": "json_object"}

    return None


def _safe_provider_error(exc: Exception) -> OpenRouterError:
    """Convert provider exceptions into safe, non-sensitive application errors."""
    if isinstance(exc, (APITimeoutError,)):
        return OpenRouterError("TIMEOUT", "The language model request timed out.")

    if isinstance(exc, APIConnectionError):
        return OpenRouterError(
            "CONNECTION_ERROR",
            "The language model service could not be reached.",
        )

    if isinstance(exc, APIStatusError):
        status_code = exc.status_code

        if status_code == 401:
            return OpenRouterError(
                "AUTHENTICATION_ERROR",
                "The language model service rejected its credentials.",
                status_code=status_code,
            )
        if status_code == 402:
            return OpenRouterError(
                "INSUFFICIENT_CREDIT",
                "The language model service has insufficient credit.",
                status_code=status_code,
            )
        if status_code == 429:
            return OpenRouterError(
                "RATE_LIMITED",
                "The language model service is temporarily rate limited.",
                status_code=status_code,
            )
        if status_code >= 500:
            return OpenRouterError(
                "PROVIDER_ERROR",
                "The language model service is temporarily unavailable.",
                status_code=status_code,
            )

        return OpenRouterError(
            "REQUEST_REJECTED",
            "The language model service rejected the request.",
            status_code=status_code,
        )

    return OpenRouterError(
        "PROVIDER_ERROR",
        "The language model request failed.",
    )


def _retry_delay(exc: Exception, attempt: int) -> float:
    """Calculate bounded exponential backoff, honoring Retry-After when present."""
    if isinstance(exc, APIStatusError):
        retry_after = exc.response.headers.get("retry-after")
        if retry_after:
            try:
                return min(max(float(retry_after), 0.0), 30.0)
            except ValueError:
                pass

    return min(
        settings.OPENROUTER_RETRY_BASE_SECONDS * (2 ** attempt),
        30.0,
    )


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, (APITimeoutError, APIConnectionError)):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code == 429 or exc.status_code >= 500
    return False


def _extract_text(response: Any) -> str:
    """Extract and validate a chat completion response."""
    if not response.choices:
        raise OpenRouterError("EMPTY_RESPONSE", "The model returned no response.")

    choice = response.choices[0]
    message = choice.message

    if getattr(message, "refusal", None):
        raise OpenRouterError(
            "REFUSAL",
            "The model could not provide a response to this request.",
        )

    if choice.finish_reason == "content_filter":
        raise OpenRouterError(
            "CONTENT_FILTERED",
            "The model response was blocked by a content filter.",
        )

    if choice.finish_reason == "length":
        raise OpenRouterError(
            "TRUNCATED",
            "The model response was incomplete. Please try again.",
        )

    content = message.content
    if not isinstance(content, str) or not content.strip():
        raise OpenRouterError("EMPTY_RESPONSE", "The model returned an empty response.")

    return content


def _log_usage(model: str, role: str, response: Any, started: float) -> None:
    usage = getattr(response, "usage", None)
    logger.info(
        "OpenRouter usage: model=%s role=%s prompt_tokens=%s "
        "completion_tokens=%s total_tokens=%s latency_ms=%s outcome=success",
        model,
        role,
        getattr(usage, "prompt_tokens", None),
        getattr(usage, "completion_tokens", None),
        getattr(usage, "total_tokens", None),
        round((time.monotonic() - started) * 1000),
    )


def _request_kwargs(
    prompt: str,
    *,
    model: str,
    system_instruction: str | None,
    temperature: float | None,
    json_mode: bool,
    response_schema: Any,
    max_output_tokens: int | None,
    media: Sequence[MediaLike] | None,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": _build_messages(
            prompt, system_instruction, media, json_mode or response_schema is not None
        ),
    }

    if temperature is not None:
        kwargs["temperature"] = temperature

    if max_output_tokens is not None:
        kwargs["max_tokens"] = max_output_tokens

    response_format = _response_format(json_mode, response_schema)
    if response_format is not None:
        kwargs["response_format"] = response_format

    return kwargs


def generate_text(
    prompt: str,
    *,
    model: str = DEFAULT_MODEL,
    system_instruction: str | None = None,
    temperature: float | None = None,
    json_mode: bool = False,
    response_schema: Any = None,
    max_output_tokens: int | None = None,
    media: Sequence[MediaLike] | None = None,
    role: str = "generation",
) -> str:
    """Synchronous one-shot generation with bounded retries."""
    client = get_client()
    kwargs = _request_kwargs(
        prompt,
        model=model,
        system_instruction=system_instruction,
        temperature=temperature,
        json_mode=json_mode,
        response_schema=response_schema,
        max_output_tokens=max_output_tokens,
        media=media,
    )

    retries = settings.OPENROUTER_MAX_RETRIES
    started = time.monotonic()

    for attempt in range(retries + 1):
        try:
            response = client.chat.completions.create(**kwargs)
            content = _extract_text(response)
            _log_usage(model, role, response, started)
            return content
        except OpenRouterError:
            raise
        except APIError as exc:
            if _is_retryable(exc) and attempt < retries:
                time.sleep(_retry_delay(exc, attempt))
                continue
            raise _safe_provider_error(exc) from None

    raise OpenRouterError("PROVIDER_ERROR", "The language model request failed.")


async def generate_text_async(
    prompt: str,
    *,
    model: str = DEFAULT_MODEL,
    system_instruction: str | None = None,
    temperature: float | None = None,
    json_mode: bool = False,
    response_schema: Any = None,
    max_output_tokens: int | None = None,
    media: Sequence[MediaLike] | None = None,
    role: str = "generation",
) -> str:
    """Asynchronous one-shot generation with bounded retries."""
    client = get_async_client()
    kwargs = _request_kwargs(
        prompt,
        model=model,
        system_instruction=system_instruction,
        temperature=temperature,
        json_mode=json_mode,
        response_schema=response_schema,
        max_output_tokens=max_output_tokens,
        media=media,
    )

    retries = settings.OPENROUTER_MAX_RETRIES
    started = time.monotonic()

    for attempt in range(retries + 1):
        try:
            response = await client.chat.completions.create(**kwargs)
            content = _extract_text(response)
            _log_usage(model, role, response, started)
            return content
        except OpenRouterError:
            raise
        except APIError as exc:
            if _is_retryable(exc) and attempt < retries:
                await asyncio.sleep(_retry_delay(exc, attempt))
                continue
            raise _safe_provider_error(exc) from None

    raise OpenRouterError("PROVIDER_ERROR", "The language model request failed.")


def generate_stream(
    *,
    user_prompt: str,
    model: str = DEFAULT_MODEL,
    system_instruction: str | None = None,
    temperature: float | None = None,
    role: str = "generation",
) -> Iterator[str]:
    """Synchronous streaming generation. Never retries after emitting a token."""
    client = get_client()
    kwargs = _request_kwargs(
        user_prompt,
        model=model,
        system_instruction=system_instruction,
        temperature=temperature,
        json_mode=False,
        response_schema=None,
        max_output_tokens=None,
        media=None,
    )

    retries = settings.OPENROUTER_MAX_RETRIES
    started = time.monotonic()

    for attempt in range(retries + 1):
        emitted = False
        completed = False
        try:
            with client.chat.completions.create(
                **kwargs, stream=True, stream_options={"include_usage": True}
            ) as stream:
                for chunk in stream:
                    if not chunk.choices:
                        if getattr(chunk, "usage", None):
                            _log_usage(model, role, chunk, started)
                        continue

                    choice = chunk.choices[0]
                    delta = choice.delta

                    if getattr(delta, "refusal", None):
                        raise OpenRouterError(
                            "REFUSAL",
                            "The model could not provide a response to this request.",
                        )

                    if choice.finish_reason == "content_filter":
                        raise OpenRouterError(
                            "CONTENT_FILTERED",
                            "The model response was blocked by a content filter.",
                        )

                    if choice.finish_reason == "length":
                        raise OpenRouterError(
                            "TRUNCATED",
                            "The model response was incomplete. Please try again.",
                        )

                    if choice.finish_reason is not None:
                        if choice.finish_reason != "stop":
                            raise OpenRouterError(
                                "UNEXPECTED_FINISH",
                                "The model ended the response unexpectedly. Please try again.",
                            )
                        completed = True

                    if delta.content:
                        emitted = True
                        yield delta.content

            if not completed:
                raise OpenRouterError(
                    "INCOMPLETE_STREAM",
                    "The model response ended unexpectedly. Please try again.",
                )
            return
        except OpenRouterError:
            raise
        except APIError as exc:
            if not emitted and _is_retryable(exc) and attempt < retries:
                time.sleep(_retry_delay(exc, attempt))
                continue
            raise _safe_provider_error(exc) from None


async def generate_stream_async(
    *,
    user_prompt: str,
    model: str = DEFAULT_MODEL,
    system_instruction: str | None = None,
    temperature: float | None = None,
    role: str = "generation",
) -> AsyncIterator[str]:
    """Asynchronous streaming generation. Never retries after emitting a token."""
    client = get_async_client()
    kwargs = _request_kwargs(
        user_prompt,
        model=model,
        system_instruction=system_instruction,
        temperature=temperature,
        json_mode=False,
        response_schema=None,
        max_output_tokens=None,
        media=None,
    )

    retries = settings.OPENROUTER_MAX_RETRIES
    started = time.monotonic()

    for attempt in range(retries + 1):
        emitted = False
        completed = False
        try:
            async with await client.chat.completions.create(
                **kwargs, stream=True, stream_options={"include_usage": True}
            ) as stream:
                async for chunk in stream:
                    if not chunk.choices:
                        if getattr(chunk, "usage", None):
                            _log_usage(model, role, chunk, started)
                        continue

                    choice = chunk.choices[0]
                    delta = choice.delta

                    if getattr(delta, "refusal", None):
                        raise OpenRouterError(
                            "REFUSAL",
                            "The model could not provide a response to this request.",
                        )

                    if choice.finish_reason == "content_filter":
                        raise OpenRouterError(
                            "CONTENT_FILTERED",
                            "The model response was blocked by a content filter.",
                        )

                    if choice.finish_reason == "length":
                        raise OpenRouterError(
                            "TRUNCATED",
                            "The model response was incomplete. Please try again.",
                        )

                    if choice.finish_reason is not None:
                        if choice.finish_reason != "stop":
                            raise OpenRouterError(
                                "UNEXPECTED_FINISH",
                                "The model ended the response unexpectedly. Please try again.",
                            )
                        completed = True

                    if delta.content:
                        emitted = True
                        yield delta.content

            if not completed:
                raise OpenRouterError(
                    "INCOMPLETE_STREAM",
                    "The model response ended unexpectedly. Please try again.",
                )
            return
        except OpenRouterError:
            raise
        except APIError as exc:
            if not emitted and _is_retryable(exc) and attempt < retries:
                await asyncio.sleep(_retry_delay(exc, attempt))
                continue
            raise _safe_provider_error(exc) from None
