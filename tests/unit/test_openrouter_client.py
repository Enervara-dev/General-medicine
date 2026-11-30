
import base64
from types import SimpleNamespace
import pytest

from graphrag.llm.openrouter_client import (
    _build_messages,
    _extract_text,
    _response_format,
    OpenRouterError,
)
from graphrag.llm.openrouter_client import (
    generate_text,
    generate_text_async,
    generate_stream,
    generate_stream_async,
)
def make_fake_client(create):
    return SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=create)
        )
    )


def test_generate_text_propagates_unexpected_errors(monkeypatch):
    def create(**kwargs):
        raise TypeError("local programming error")

    monkeypatch.setattr(
        "graphrag.llm.openrouter_client.get_client",
        lambda: make_fake_client(create),
    )

    with pytest.raises(TypeError, match="local programming error"):
        generate_text("Test prompt")


@pytest.mark.asyncio
async def test_generate_text_async_propagates_unexpected_errors(monkeypatch):
    async def create(**kwargs):
        raise TypeError("local programming error")

    monkeypatch.setattr(
        "graphrag.llm.openrouter_client.get_async_client",
        lambda: make_fake_client(create),
    )

    with pytest.raises(TypeError, match="local programming error"):
        await generate_text_async("Test prompt")


def test_generate_stream_propagates_unexpected_errors(monkeypatch):
    def create(**kwargs):
        raise TypeError("local programming error")

    monkeypatch.setattr(
        "graphrag.llm.openrouter_client.get_client",
        lambda: make_fake_client(create),
    )

    with pytest.raises(TypeError, match="local programming error"):
        list(generate_stream(user_prompt="Test prompt"))


@pytest.mark.asyncio
async def test_generate_stream_async_propagates_unexpected_errors(monkeypatch):
    async def create(**kwargs):
        raise TypeError("local programming error")

    monkeypatch.setattr(
        "graphrag.llm.openrouter_client.get_async_client",
        lambda: make_fake_client(create),
    )

    with pytest.raises(TypeError, match="local programming error"):
        async for _ in generate_stream_async(user_prompt="Test prompt"):
            pass

def test_build_messages_without_system_instruction():
    messages = _build_messages("What causes a headache?")

    assert messages == [
        {"role": "user", "content": "What causes a headache?"}
    ]


def test_build_messages_with_system_instruction():
    messages = _build_messages(
        "Explain hypertension.",
        system_instruction="You are a medical assistant.",
    )

    assert messages == [
        {"role": "system", "content": "You are a medical assistant."},
        {"role": "user", "content": "Explain hypertension."},
    ]


def test_build_messages_adds_json_instruction():
    messages = _build_messages("Analyze this query.", json_mode=True)

    assert messages[0]["role"] == "system"
    assert "valid JSON only" in messages[0]["content"]


def test_build_messages_does_not_duplicate_json_instruction():
    messages = _build_messages(
        "Return valid JSON describing the result.",
        json_mode=True,
    )

    assert len(messages) == 1


def test_build_messages_encodes_image_as_data_url():
    image_bytes = b"test-image-data"
    media = SimpleNamespace(
        data=image_bytes,
        mime_type="image/png",
    )

    messages = _build_messages(
        "Describe this image.",
        media=[media],
    )

    content = messages[0]["content"]
    expected_image = (
        "data:image/png;base64,"
        + base64.b64encode(image_bytes).decode("ascii")
    )

    assert content[0] == {"type": "text", "text": "Describe this image."}
    assert content[1]["type"] == "image_url"
    assert content[1]["image_url"]["url"] == expected_image


def test_response_format_json_mode():
    assert _response_format(True) == {"type": "json_object"}


def test_response_format_disabled():
    assert _response_format(False) is None


def test_extract_text_returns_valid_content():
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="A valid response.", refusal=None),
                finish_reason="stop",
            )
        ]
    )

    assert _extract_text(response) == "A valid response."


def test_extract_text_rejects_empty_choices():
    response = SimpleNamespace(choices=[])

    try:
        _extract_text(response)
        assert False, "Expected OpenRouterError"
    except OpenRouterError as exc:
        assert exc.code == "EMPTY_RESPONSE"


def test_extract_text_rejects_refusal():
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=None, refusal="Request refused"),
                finish_reason="stop",
            )
        ]
    )

    try:
        _extract_text(response)
        assert False, "Expected OpenRouterError"
    except OpenRouterError as exc:
        assert exc.code == "REFUSAL"


def test_extract_text_rejects_truncated_response():
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="Incomplete", refusal=None),
                finish_reason="length",
            )
        ]
    )

    try:
        _extract_text(response)
        assert False, "Expected OpenRouterError"
    except OpenRouterError as exc:
        assert exc.code == "TRUNCATED"
import httpx2
import pytest
from openai import APIStatusError

from graphrag.llm.openrouter_client import (
    _get_api_key,
    _is_retryable,
    _retry_delay,
    _safe_provider_error,
)


def make_status_error(status_code, headers=None):
    request = httpx2.Request(
        "POST",
        "https://openrouter.ai/api/v1/chat/completions",
    )
    response = httpx2.Response(
        status_code=status_code,
        headers=headers or {},
        request=request,
    )
    return APIStatusError(
        "Provider request failed",
        response=response,
        body=None,
    )


def test_missing_api_key_raises_sanitized_error(monkeypatch):
    monkeypatch.setattr(
        "graphrag.llm.openrouter_client.settings.OPENROUTER_API_KEY",
        None,
    )

    with pytest.raises(OpenRouterError) as exc:
        _get_api_key()

    assert exc.value.code == "MISSING_API_KEY"


@pytest.mark.parametrize(
    ("status_code", "expected_code"),
    [
        (401, "AUTHENTICATION_ERROR"),
        (402, "INSUFFICIENT_CREDIT"),
        (429, "RATE_LIMITED"),
        (500, "PROVIDER_ERROR"),
        (400, "REQUEST_REJECTED"),
    ],
)
def test_status_errors_are_sanitized(status_code, expected_code):
    error = make_status_error(status_code)

    result = _safe_provider_error(error)

    assert result.code == expected_code
    assert "Provider request failed" not in str(result)


@pytest.mark.parametrize("status_code", [429, 500, 502, 503])
def test_retryable_status_errors(status_code):
    assert _is_retryable(make_status_error(status_code))


@pytest.mark.parametrize("status_code", [400, 401, 402, 403, 404])
def test_non_retryable_status_errors(status_code):
    assert not _is_retryable(make_status_error(status_code))


def test_retry_delay_honors_retry_after_header():
    error = make_status_error(429, headers={"Retry-After": "3"})

    assert _retry_delay(error, attempt=0) == 3.0


def test_retry_delay_caps_retry_after():
    error = make_status_error(429, headers={"Retry-After": "120"})

    assert _retry_delay(error, attempt=0) <= 30.0


def test_retry_delay_uses_exponential_backoff():
    assert _retry_delay(Exception(), attempt=0) == 1.0
    assert _retry_delay(Exception(), attempt=1) == 2.0
    assert _retry_delay(Exception(), attempt=2) == 4.0


def test_generate_text_retries_rate_limit_then_succeeds(monkeypatch):
    attempts = 0

    def create(**kwargs):
        nonlocal attempts
        attempts += 1

        if attempts < 3:
            raise make_status_error(429)

        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="Successful response.",
                        refusal=None,
                    ),
                    finish_reason="stop",
                )
            ],
            usage=None,
        )

    monkeypatch.setattr(
        "graphrag.llm.openrouter_client.get_client",
        lambda: make_fake_client(create),
    )
    monkeypatch.setattr(
        "graphrag.llm.openrouter_client.settings.OPENROUTER_MAX_RETRIES",
        2,
    )
    monkeypatch.setattr(
        "graphrag.llm.openrouter_client.time.sleep",
        lambda _: None,
    )

    result = generate_text("Test prompt")

    assert result == "Successful response."
    assert attempts == 3


@pytest.mark.asyncio
async def test_generate_text_async_retries_rate_limit_then_succeeds(monkeypatch):
    attempts = 0

    async def create(**kwargs):
        nonlocal attempts
        attempts += 1

        if attempts < 3:
            raise make_status_error(429)

        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="Async successful response.",
                        refusal=None,
                    ),
                    finish_reason="stop",
                )
            ],
            usage=None,
        )

    async def no_sleep(_):
        pass

    monkeypatch.setattr(
        "graphrag.llm.openrouter_client.get_async_client",
        lambda: make_fake_client(create),
    )
    monkeypatch.setattr(
        "graphrag.llm.openrouter_client.settings.OPENROUTER_MAX_RETRIES",
        2,
    )
    monkeypatch.setattr(
        "graphrag.llm.openrouter_client.asyncio.sleep",
        no_sleep,
    )

    result = await generate_text_async("Test prompt")

    assert result == "Async successful response."
    assert attempts == 3


def test_generate_stream_retries_before_first_token(monkeypatch):
    attempts = 0

    class FakeStream:
        def __enter__(self):
            return iter([
                SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(content="Hello"),
                            finish_reason=None,
                        )
                    ]
                ),
                SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(content=None),
                            finish_reason="stop",
                        )
                    ]
                ),
            ])

        def __exit__(self, *args):
            return False

    def create(**kwargs):
        nonlocal attempts
        attempts += 1

        if attempts == 1:
            raise make_status_error(429)

        return FakeStream()

    monkeypatch.setattr(
        "graphrag.llm.openrouter_client.get_client",
        lambda: make_fake_client(create),
    )
    monkeypatch.setattr(
        "graphrag.llm.openrouter_client.settings.OPENROUTER_MAX_RETRIES",
        2,
    )
    monkeypatch.setattr(
        "graphrag.llm.openrouter_client.time.sleep",
        lambda _: None,
    )

    result = list(generate_stream(user_prompt="Test prompt"))

    assert result == ["Hello"]
    assert attempts == 2


def test_generate_stream_does_not_retry_after_emitting_token(monkeypatch):
    attempts = 0

    class FakeStream:
        def __enter__(self):
            def chunks():
                yield SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(content="Partial"),
                            finish_reason=None,
                        )
                    ]
                )
                raise make_status_error(429)

            return chunks()

        def __exit__(self, *args):
            return False

    def create(**kwargs):
        nonlocal attempts
        attempts += 1
        return FakeStream()

    monkeypatch.setattr(
        "graphrag.llm.openrouter_client.get_client",
        lambda: make_fake_client(create),
    )
    monkeypatch.setattr(
        "graphrag.llm.openrouter_client.settings.OPENROUTER_MAX_RETRIES",
        2,
    )
    monkeypatch.setattr(
        "graphrag.llm.openrouter_client.time.sleep",
        lambda _: None,
    )

    with pytest.raises(OpenRouterError) as exc:
        list(generate_stream(user_prompt="Test prompt"))

    assert exc.value.code == "RATE_LIMITED"
    assert attempts == 1


@pytest.mark.asyncio
async def test_generate_stream_async_retries_before_first_token(monkeypatch):
    attempts = 0

    class FakeStream:
        async def __aenter__(self):
            async def chunks():
                yield SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(content="Hello async"),
                            finish_reason=None,
                        )
                    ]
                )
                yield SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(content=None),
                            finish_reason="stop",
                        )
                    ]
                )

            return chunks()

        async def __aexit__(self, *args):
            return False

    async def create(**kwargs):
        nonlocal attempts
        attempts += 1

        if attempts == 1:
            raise make_status_error(429)

        return FakeStream()

    async def no_sleep(_):
        pass

    monkeypatch.setattr(
        "graphrag.llm.openrouter_client.get_async_client",
        lambda: make_fake_client(create),
    )
    monkeypatch.setattr(
        "graphrag.llm.openrouter_client.settings.OPENROUTER_MAX_RETRIES",
        2,
    )
    monkeypatch.setattr(
        "graphrag.llm.openrouter_client.asyncio.sleep",
        no_sleep,
    )

    result = [
        token
        async for token in generate_stream_async(user_prompt="Test prompt")
    ]

    assert result == ["Hello async"]
    assert attempts == 2


@pytest.mark.asyncio
async def test_generate_stream_async_does_not_retry_after_emitting_token(monkeypatch):
    attempts = 0

    class FakeStream:
        async def __aenter__(self):
            async def chunks():
                yield SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(content="Partial async"),
                            finish_reason=None,
                        )
                    ]
                )
                raise make_status_error(429)

            return chunks()

        async def __aexit__(self, *args):
            return False

    async def create(**kwargs):
        nonlocal attempts
        attempts += 1
        return FakeStream()

    async def no_sleep(_):
        pass

    monkeypatch.setattr(
        "graphrag.llm.openrouter_client.get_async_client",
        lambda: make_fake_client(create),
    )
    monkeypatch.setattr(
        "graphrag.llm.openrouter_client.settings.OPENROUTER_MAX_RETRIES",
        2,
    )
    monkeypatch.setattr(
        "graphrag.llm.openrouter_client.asyncio.sleep",
        no_sleep,
    )

    with pytest.raises(OpenRouterError) as exc:
        async for _ in generate_stream_async(user_prompt="Test prompt"):
            pass

    assert exc.value.code == "RATE_LIMITED"
    assert attempts == 1


def test_generate_text_stops_after_retry_limit(monkeypatch):
    attempts = 0

    def create(**kwargs):
        nonlocal attempts
        attempts += 1
        raise make_status_error(429)

    monkeypatch.setattr(
        "graphrag.llm.openrouter_client.get_client",
        lambda: make_fake_client(create),
    )
    monkeypatch.setattr(
        "graphrag.llm.openrouter_client.settings.OPENROUTER_MAX_RETRIES",
        2,
    )
    monkeypatch.setattr(
        "graphrag.llm.openrouter_client.time.sleep",
        lambda _: None,
    )

    with pytest.raises(OpenRouterError) as exc:
        generate_text("Test prompt")

    assert exc.value.code == "RATE_LIMITED"
    assert attempts == 3

def test_generate_stream_rejects_missing_terminal_chunk(monkeypatch):
    class FakeStream:
        def __enter__(self):
            return iter([
                SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(content="Partial"),
                            finish_reason=None,
                        )
                    ]
                )
            ])

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(
        "graphrag.llm.openrouter_client.get_client",
        lambda: make_fake_client(lambda **kwargs: FakeStream()),
    )

    with pytest.raises(OpenRouterError) as exc:
        list(generate_stream(user_prompt="Test prompt"))

    assert exc.value.code == "INCOMPLETE_STREAM"


@pytest.mark.asyncio
async def test_generate_stream_async_rejects_missing_terminal_chunk(monkeypatch):
    class FakeStream:
        async def __aenter__(self):
            async def chunks():
                yield SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(content="Partial"),
                            finish_reason=None,
                        )
                    ]
                )

            return chunks()

        async def __aexit__(self, *args):
            return False

    async def create(**kwargs):
        return FakeStream()

    monkeypatch.setattr(
        "graphrag.llm.openrouter_client.get_async_client",
        lambda: make_fake_client(create),
    )

    with pytest.raises(OpenRouterError) as exc:
        async for _ in generate_stream_async(user_prompt="Test prompt"):
            pass

    assert exc.value.code == "INCOMPLETE_STREAM"

def test_generate_stream_rejects_unexpected_finish_reason(monkeypatch):
    class FakeStream:
        def __enter__(self):
            return iter([
                SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(content="Partial"),
                            finish_reason="tool_calls",
                        )
                    ]
                )
            ])

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(
        "graphrag.llm.openrouter_client.get_client",
        lambda: make_fake_client(lambda **kwargs: FakeStream()),
    )

    with pytest.raises(OpenRouterError) as exc:
        list(generate_stream(user_prompt="Test prompt"))

    assert exc.value.code == "UNEXPECTED_FINISH"


@pytest.mark.asyncio
async def test_generate_stream_async_rejects_unexpected_finish_reason(monkeypatch):
    class FakeStream:
        async def __aenter__(self):
            async def chunks():
                yield SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(content="Partial"),
                            finish_reason="tool_calls",
                        )
                    ]
                )

            return chunks()

        async def __aexit__(self, *args):
            return False

    async def create(**kwargs):
        return FakeStream()

    monkeypatch.setattr(
        "graphrag.llm.openrouter_client.get_async_client",
        lambda: make_fake_client(create),
    )

    with pytest.raises(OpenRouterError) as exc:
        async for _ in generate_stream_async(user_prompt="Test prompt"):
            pass

    assert exc.value.code == "UNEXPECTED_FINISH"
