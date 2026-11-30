import logging

from chunking.llm import retry_engine


class FakeLLMEngine:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    def extract_structured_data(self, text, schema_json, max_retries=3, force_fallback=False):
        self.calls.append({
            "text": text,
            "force_fallback": force_fallback,
            "max_retries": max_retries,
        })
        return next(self.responses)


class FakeValidator:
    def __init__(self, responses):
        self.responses = iter(responses)

    def validate(self, raw_output):
        result = next(self.responses)
        if isinstance(result, Exception):
            raise result
        return result


def create_extractor(monkeypatch, llm, validator):
    monkeypatch.setattr(retry_engine, "LLMEngine", lambda: llm)
    monkeypatch.setattr(retry_engine, "OutputValidator", lambda: validator)
    return retry_engine.ExtractionWithRetry()


def test_primary_success(monkeypatch):
    expected = object()
    llm = FakeLLMEngine([('{"chunks": []}', "")])
    validator = FakeValidator([expected])

    extractor = create_extractor(monkeypatch, llm, validator)

    result = extractor.run("Medical source text")

    assert result is expected
    assert len(llm.calls) == 1
    assert llm.calls[0]["force_fallback"] is False


def test_primary_failure_then_fallback_success(monkeypatch):
    expected = object()
    llm = FakeLLMEngine([
        (None, "OpenRouter model request failed"),
        ('{"chunks": []}', ""),
    ])
    validator = FakeValidator([expected])

    extractor = create_extractor(monkeypatch, llm, validator)

    result = extractor.run("Medical source text")

    assert result is expected
    assert len(llm.calls) == 2
    assert llm.calls[0]["force_fallback"] is False
    assert llm.calls[1]["force_fallback"] is True


def test_invalid_primary_output_then_fallback_success(monkeypatch):
    expected = object()
    llm = FakeLLMEngine([
        ('{"invalid": true}', ""),
        ('{"chunks": []}', ""),
    ])
    validator = FakeValidator([
        ValueError("Schema validation failed"),
        expected,
    ])

    extractor = create_extractor(monkeypatch, llm, validator)

    result = extractor.run("Sensitive medical source text")

    assert result is expected
    assert len(llm.calls) == 2
    assert llm.calls[1]["force_fallback"] is True
    assert "Sensitive medical source text" in llm.calls[1]["text"]
    assert '{"invalid": true}' in llm.calls[1]["text"]


def test_both_attempts_fail_without_persisting_medical_data(
    monkeypatch, tmp_path, caplog
):
    medical_text = "Unique sensitive patient information"
    llm = FakeLLMEngine([
        (None, "Provider unavailable"),
        (None, "Provider unavailable"),
    ])
    validator = FakeValidator([])

    extractor = create_extractor(monkeypatch, llm, validator)
    monkeypatch.chdir(tmp_path)

    with caplog.at_level(logging.ERROR):
        result = extractor.run(medical_text)

    assert result is None
    assert len(llm.calls) == 2
    assert "Clinical extraction failed" in caplog.text
    assert "provider" in caplog.text
    assert medical_text not in caplog.text
    assert list(tmp_path.rglob("*.txt")) == []