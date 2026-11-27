from chunking.llm import client
import pytest

class FakeProvider:
    def __init__(self, model_name, responses):
        self.model_name = model_name
        self.responses = iter(responses)
        self.calls = []

    def generate_json(self, prompt, schema_json):
        self.calls.append(prompt)
        return next(self.responses)


def setup_engine(monkeypatch, primary_responses, fallback_responses):
    providers = {}

    def fake_provider(model_name):
        responses = (
            primary_responses
            if model_name == client.settings.model_primary
            else fallback_responses
        )
        provider = FakeProvider(model_name, responses)
        providers[model_name] = provider
        return provider

    monkeypatch.setattr(client, "OpenRouterClient", fake_provider)

    return client.LLMEngine(), providers


def test_primary_provider_success(monkeypatch):
    engine, providers = setup_engine(
        monkeypatch,
        [("primary result", "")],
        [("fallback result", "")],
    )

    result, error = engine.extract_structured_data("medical text", "{}")

    assert result == "primary result"
    assert error == ""
    assert len(providers[client.settings.model_primary].calls) == 1
    assert len(providers[client.settings.model_fallback].calls) == 0


def test_primary_failure_then_fallback(monkeypatch):
    engine, providers = setup_engine(
        monkeypatch,
        [(None, "Primary failed")],
        [("fallback result", "")],
    )

    result, error = engine.extract_structured_data(
        "medical text",
        "{}",
        max_retries=2,
    )

    assert result == "fallback result"
    assert error == ""
    assert len(providers[client.settings.model_primary].calls) == 1
    assert len(providers[client.settings.model_fallback].calls) == 1
    assert providers[client.settings.model_fallback].calls[0] == "medical text"


def test_force_fallback_skips_primary(monkeypatch):
    engine, providers = setup_engine(
        monkeypatch,
        [("primary result", "")],
        [("fallback result", "")],
    )

    result, error = engine.extract_structured_data(
        "medical text",
        "{}",
        max_retries=1,
        force_fallback=True,
    )

    assert result == "fallback result"
    assert error == ""
    assert len(providers[client.settings.model_primary].calls) == 0
    assert len(providers[client.settings.model_fallback].calls) == 1


def test_both_providers_fail(monkeypatch):
    engine, providers = setup_engine(
        monkeypatch,
        [(None, "Primary failed")],
        [(None, "Fallback failed")],
    )

    result, error = engine.extract_structured_data(
        "medical text",
        "{}",
        max_retries=2,
    )

    assert result is None
    assert error == "Max retries exceeded"
    assert len(providers[client.settings.model_primary].calls) == 1
    assert len(providers[client.settings.model_fallback].calls) == 1

def test_invalid_retry_count_raises_value_error(monkeypatch):
    engine, _ = setup_engine(
        monkeypatch,
        [("primary result", "")],
        [("fallback result", "")],
    )

    with pytest.raises(ValueError, match="max_retries must be at least 1"):
        engine.extract_structured_data(
            "medical text",
            "{}",
            max_retries=0,
        )
