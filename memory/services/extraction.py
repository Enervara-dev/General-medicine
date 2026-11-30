"""
ExtractionService — turn raw conversation text into ClinicalFactCandidate[].

Strategy:
    1. Cheap rule-based pre-extraction for high-confidence patterns
       (re-use the legacy regex set from state_extractor.py during migration).
    2. LLM call against a small fast OpenRouter model in JSON mode.
    3. Merge + dedupe.

The service does NOT persist anything — it only proposes. Persistence is the
ConsolidationService's job.
"""

from __future__ import annotations

import json
import logging
from typing import Iterable

from graphrag.config.settings import settings
from graphrag.llm.openrouter_client import DEFAULT_MODEL, generate_text_async
from memory.prompts.extraction import (
    EXTRACTION_JSON_SCHEMA,
    EXTRACTION_SYSTEM_PROMPT,
)
from memory.schemas.fact import ClinicalFactCandidate

logger = logging.getLogger(__name__)


_DEFAULT_MODEL = getattr(settings, "EXTRACTION_MODEL", None) or DEFAULT_MODEL

# Schema reminder appended to the prompt so the model emits a stable shape.
# OpenRouter JSON mode requests a JSON response; this
# guides the structure since we don't pass an OpenAPI response_schema (the
# legacy schema contains fields that we don't pass as a provider-specific
# response schema.
_SCHEMA_HINT = (
    "Emit a single JSON object: {\"facts\": [...]}. "
    "Each fact must include fact_type, canonical_name, value, "
    "confidence, importance, negated. fact_type must be one of: "
    "symptom, medication, allergy, condition, lab_value, vital, "
    "lifestyle, social, family_history, adherence, emotional, preference."
)


class ExtractionService:
    """Extract ClinicalFactCandidate objects from a single patient utterance."""

    def __init__(
        self,
        *,
        model: str = _DEFAULT_MODEL,
        min_confidence: float = 0.6,
    ) -> None:
        self._model = model
        self._min_confidence = min_confidence

    async def extract(
        self,
        utterance: str,
        *,
        prior_state_hint: str | None = None,
    ) -> list[ClinicalFactCandidate]:
        """
        Extract facts from `utterance`. `prior_state_hint` is a short summary
        passed in to give the model resolution context (e.g. "patient has
        active fever; if they say 'better now' interpret as fever resolution").
        """
        if not utterance or not utterance.strip():
            return []
        if not settings.OPENROUTER_API_KEY:
            logger.warning("OPENROUTER_API_KEY missing — extraction disabled")
            return []

        user_prompt = utterance.strip()
        if prior_state_hint:
            user_prompt = (
                f"[Prior state hint: {prior_state_hint}]\n\n"
                f"Utterance:\n{utterance.strip()}"
            )

        system_instruction = EXTRACTION_SYSTEM_PROMPT + "\n\n" + _SCHEMA_HINT

        try:
            content = await generate_text_async(
                user_prompt,
                model=self._model,
                system_instruction=system_instruction,
                temperature=0,
                json_mode=True,
            )
        except Exception as exc:
            logger.error(
                "Extraction LLM call failed (error_type=%s)",
                type(exc).__name__,
            )
            return []

        try:
            parsed = json.loads(content) if content else {}
            raw_facts = parsed.get("facts", []) if isinstance(parsed, dict) else []
        except json.JSONDecodeError as exc:
            logger.warning("Extraction LLM returned malformed JSON: %s", exc)
            return []

        candidates: list[ClinicalFactCandidate] = []
        for raw in raw_facts:
            try:
                cand = ClinicalFactCandidate.model_validate(raw)
            except Exception as exc:
                logger.debug("Skipping invalid extraction row: %s", exc)
                continue
            if cand.confidence < self._min_confidence:
                continue
            candidates.append(cand)

        return self._dedupe(candidates)

    # ------------------------------------------------------------------

    @staticmethod
    def _dedupe(
        candidates: Iterable[ClinicalFactCandidate],
    ) -> list[ClinicalFactCandidate]:
        """Collapse exact (fact_type, canonical_name, negated) duplicates."""
        seen: dict[tuple[str, str, bool], ClinicalFactCandidate] = {}
        for c in candidates:
            key = (c.fact_type.value, c.canonical_name.lower().strip(), c.negated)
            if key not in seen or c.confidence > seen[key].confidence:
                seen[key] = c
        return list(seen.values())


# Reference the legacy OpenAI-style schema so the import path still resolves
# for any external caller that imported it through this module historically.
__all__ = ["ExtractionService", "EXTRACTION_JSON_SCHEMA"]
