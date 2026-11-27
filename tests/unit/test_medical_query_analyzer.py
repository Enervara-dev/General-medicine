import json
from unittest.mock import AsyncMock, Mock

import pytest

from app.core.exceptions import UpstreamUnavailable
from graphrag.config.settings import settings
from graphrag.query_understanding.analyzer import MedicalQueryAnalyzer

def valid_analysis():
    return {
        "domain": "health",
        "intent": "symptom_query",
        "risk_level": "low",
        "risk_reason": "",
        "medical_entities": {
            "symptoms": ["headache"],
            "drugs": [],
            "conditions": [],
            "allergies": [],
            "duration": [],
            "severity": [],
            "negated": [],
        },
        "original_query": "I have a headache",
        "rewritten_query": "Patient reports a headache",
        "answer_style": "factual",
        "response_mode": "generative_answer",
        "response_depth": "medium",
        "leading_diagnosis": "",
        "diagnostic_confidence": 30,
        "needs_followup": True,
        "followup_questions": ["How long have you had the headache?"],
        "final_action": "retrieve",
    }

@pytest.fixture
def analyzer(monkeypatch):
    monkeypatch.setattr(settings, "OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(settings, "QUERY_ANALYZER_MODEL", "openai/gpt-4o")
    monkeypatch.setattr(
        settings,
        "QUERY_ANALYZER_FALLBACK_MODEL",
        "google/gemini-2.5-flash-lite",
    )
    return MedicalQueryAnalyzer()


def test_primary_model_success_does_not_call_fallback(analyzer, monkeypatch):
    expected = valid_analysis()
    generate = Mock(return_value=json.dumps(expected))

    monkeypatch.setattr(
        "graphrag.query_understanding.analyzer.generate_text",
        generate,
    )

    result = analyzer.analyze("I have a headache")

    assert result == expected
    assert generate.call_count == 1
    assert generate.call_args.kwargs["model"] == "openai/gpt-4o"
    assert generate.call_args.kwargs["role"] == "query_analysis"


def test_primary_failure_uses_fallback(analyzer, monkeypatch):
    from graphrag.llm.openrouter_client import OpenRouterError

    expected = valid_analysis()
    generate = Mock(
        side_effect=[
            OpenRouterError("PROVIDER_ERROR", "Provider unavailable"),
            json.dumps(expected),
        ]
    )

    monkeypatch.setattr(
        "graphrag.query_understanding.analyzer.generate_text",
        generate,
    )

    result = analyzer.analyze("I have a headache")

    assert result == expected
    assert [c.kwargs["model"] for c in generate.call_args_list] == [
        "openai/gpt-4o",
        "google/gemini-2.5-flash-lite",
    ]


def test_invalid_primary_json_uses_fallback(analyzer, monkeypatch):
    expected = valid_analysis()
    generate = Mock(side_effect=["not valid JSON", json.dumps(expected)])

    monkeypatch.setattr(
        "graphrag.query_understanding.analyzer.generate_text",
        generate,
    )

    result = analyzer.analyze("I have a headache")

    assert result == expected
    assert generate.call_count == 2


def test_both_models_failing_raise_upstream_unavailable(analyzer, monkeypatch):
    from graphrag.llm.openrouter_client import OpenRouterError

    generate = Mock(
        side_effect=OpenRouterError("PROVIDER_ERROR", "Provider unavailable")
    )
    monkeypatch.setattr(
        "graphrag.query_understanding.analyzer.generate_text",
        generate,
    )

    with pytest.raises(UpstreamUnavailable):
        analyzer.analyze("I have a headache")

    assert generate.call_count == 2


def test_missing_api_key_raises_upstream_unavailable(monkeypatch):
    monkeypatch.setattr(settings, "OPENROUTER_API_KEY", None)
    generate = Mock()
    monkeypatch.setattr(
        "graphrag.query_understanding.analyzer.generate_text",
        generate,
    )

    analyzer = MedicalQueryAnalyzer()

    with pytest.raises(UpstreamUnavailable):
        analyzer.analyze("I have a headache")

    generate.assert_not_called()


@pytest.mark.asyncio
async def test_async_primary_success_does_not_call_fallback(analyzer, monkeypatch):
    expected = valid_analysis()
    generate = AsyncMock(return_value=json.dumps(expected))

    monkeypatch.setattr(
        "graphrag.query_understanding.analyzer.generate_text_async",
        generate,
    )

    result = await analyzer.aanalyze("I have a headache")

    assert result == expected
    assert generate.call_count == 1
    assert generate.call_args.kwargs["model"] == "openai/gpt-4o"


@pytest.mark.asyncio
async def test_async_primary_failure_uses_fallback(analyzer, monkeypatch):
    from graphrag.llm.openrouter_client import OpenRouterError

    expected = valid_analysis()
    generate = AsyncMock(
        side_effect=[
            OpenRouterError("PROVIDER_ERROR", "Provider unavailable"),
            json.dumps(expected),
        ]
    )

    monkeypatch.setattr(
        "graphrag.query_understanding.analyzer.generate_text_async",
        generate,
    )

    result = await analyzer.aanalyze("I have a headache")

    assert result == expected
    assert [
        c.kwargs["model"] for c in generate.call_args_list
    ] == [
        "openai/gpt-4o",
        "google/gemini-2.5-flash-lite",
    ]


@pytest.mark.asyncio
async def test_async_both_models_failing_raise_upstream_unavailable(analyzer, monkeypatch):
    from graphrag.llm.openrouter_client import OpenRouterError

    generate = AsyncMock(
        side_effect=OpenRouterError("PROVIDER_ERROR", "Provider unavailable")
    )

    monkeypatch.setattr(
        "graphrag.query_understanding.analyzer.generate_text_async",
        generate,
    )

    with pytest.raises(UpstreamUnavailable):
        await analyzer.aanalyze("I have a headache")

    assert generate.call_count == 2
def test_incomplete_primary_response_uses_fallback(analyzer, monkeypatch):
    expected = valid_analysis()
    generate = Mock(side_effect=["{}", json.dumps(expected)])

    monkeypatch.setattr(
        "graphrag.query_understanding.analyzer.generate_text",
        generate,
    )

    result = analyzer.analyze("I have a headache")

    assert result == expected
    assert generate.call_count == 2
    assert generate.call_args_list[1].kwargs["model"] == (
        "google/gemini-2.5-flash-lite"
    )

@pytest.mark.parametrize(
    ("intent", "risk_level", "final_action", "valid"),
    [
        ("emergency", "critical", "emergency_redirect", True),
        ("emergency", "critical", "mental_health_crisis", True),
        ("symptom_query", "critical", "retrieve", False),
        ("symptom_query", "critical", "emergency_redirect", False),
        ("emergency", "high", "emergency_redirect", False),
        ("emergency", "high", "retrieve", False),
        ("symptom_query", "high", "retrieve", True),
    ],
)
def test_emergency_classification_consistency(
    intent, risk_level, final_action, valid
):
    analysis = valid_analysis()
    analysis["intent"] = intent
    analysis["risk_level"] = risk_level
    analysis["final_action"] = final_action

    if valid:
        assert MedicalQueryAnalyzer._parse_analysis(json.dumps(analysis)) == analysis
    else:
        with pytest.raises(ValueError):
            MedicalQueryAnalyzer._parse_analysis(json.dumps(analysis))
