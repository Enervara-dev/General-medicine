"""
Async streaming adapter for the OpenRouter API.

The OpenRouter client provides native async token streaming, so no
background thread or queue is required.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

from graphrag.llm.openrouter_client import generate_stream_async


async def stream_openrouter_tokens(
    *,
    model: str,
    system_instruction: str | None,
    user_prompt: str,
    temperature: float = 0.2,
) -> AsyncIterator[str]:
    """
    Yield OpenRouter response tokens as an async generator.
    """

    async for chunk in generate_stream_async(
        model=model,
        system_instruction=system_instruction,
        user_prompt=user_prompt,
        temperature=temperature,
    ):
        yield chunk
