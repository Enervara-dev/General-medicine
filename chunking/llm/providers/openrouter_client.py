
import logging
from typing import Optional

from graphrag.llm.openrouter_client import OpenRouterError, generate_text
from chunking.llm.providers.base import BaseLLMProvider

logger = logging.getLogger(__name__)


class OpenRouterClient(BaseLLMProvider):
    """
    Structured-JSON extraction provider backed by OpenRouter.
    """

    def __init__(self, model_name: str):
        super().__init__(model_name)

    def generate_json(self, prompt: str, schema_json: str) -> tuple[Optional[str], str]:
        full_prompt = f"""
You are a clinical knowledge extraction engine.

Your task is to convert the given medical text into STRICT structured JSON for a Graph-based medical reasoning system.

-----------------------------------
CRITICAL RULES (NON-NEGOTIABLE)
-----------------------------------

1. OUTPUT FORMAT
- Output MUST be valid JSON only
- No explanations, no markdown, no extra text
- Must strictly follow the schema

2. FULL ENTITY RECALL (MANDATORY)
- Extract ALL clinical entities present in the text.
- Do NOT miss:
  - diseases and syndromes
  - symptoms
  - drugs and drug classes (represent as intervention where appropriate)
  - procedures and diagnostic tests (represent as clinical_process where appropriate)
  - biological mechanisms and receptors (e.g., 5-HT3, NK1)
  - risk factors and biomarkers
  - anatomical entities
- Use ONLY entity types permitted by the output schema.
- Every chunk MUST contain at least 5 entities.
- Prioritize complete entity recall without inventing entities.

3. RELATION DENSITY (MANDATORY)
- Every entity should participate in at least one meaningful relation whenever logically possible.
- Extract all meaningful relations using ONLY the relation types permitted by the output schema.
- Prefer accurate relations over speculative ones.
- Every relation source and target must refer to an entity name in the same chunk.
- Ensure the number of relations is at least half the number of entities.

4. STRUCTURE-AWARE SPLITTING
- If input contains MULTIPLE clinical concepts:
  → SPLIT internally into MULTIPLE chunks
- Each chunk must represent:
  → ONE dominant clinical concept (disease / drug class / mechanism)

Examples of split triggers:
- new disease mentioned
- new drug class introduced
- new section (e.g., "MECHANISM", "TREATMENT")
- tables or lists

5. NOISE REMOVAL
- IGNORE:
  - figure captions
  - table labels (e.g., TABLE 6-5)
  - page headers/footers
  - broken OCR tokens

6. TOKEN CONTROL
- Each chunk MUST be concise (approx 150–350 tokens)
- NEVER merge large sections into one chunk

7. NORMALIZATION
- Normalize entity names:
  - lowercase
  - snake_case for normalized_name
- Keep original name also

-----------------------------------
OUTPUT SCHEMA (STRICT)
-----------------------------------
{schema_json}

-----------------------------------
QUALITY CHECK BEFORE OUTPUT
-----------------------------------

Before returning JSON, verify:

- Did I extract ALL entities? (not just obvious ones)
- Are relations dense and meaningful?
- Did I split multiple concepts into separate chunks?
- Is there any noise or irrelevant text included?
- Is JSON strictly valid?
- Do all entity types and relation types comply with the output schema?

If ANY answer is NO → FIX before output.

-----------------------------------
INPUT TEXT
-----------------------------------

{prompt}
"""

        try:
            content = generate_text(
                full_prompt,
                model=self.model_name,
                temperature=0.1,
                json_mode=True,
            )
            return content, ""
        except OpenRouterError as exc:
            logger.warning(
                "OpenRouter provider failed on model %s: %s",
                self.model_name,
                type(exc).__name__,
            )
            return None, "OpenRouter model request failed"
