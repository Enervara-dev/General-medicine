import logging
from typing import Optional

from chunking.config.settings import settings
from chunking.llm.providers.openrouter_client import OpenRouterClient


logger = logging.getLogger(__name__)


class LLMEngine:
    def __init__(self):
        # Both providers use OpenRouter, differing only in model size.
        self.primary_provider = OpenRouterClient(settings.model_primary)
        self.fallback_provider = OpenRouterClient(settings.model_fallback)

    def extract_structured_data(
        self,
        text: str,
        schema_json: str,
        max_retries: int = 3,
        force_fallback: bool = False,
    ) -> tuple[Optional[str], str]:
        """
        Coordinates extraction attempts across primary and fallback models.

        max_retries represents the total number of attempts.
        """
        if max_retries < 1:
            raise ValueError("max_retries must be at least 1")

        for attempt in range(max_retries):
            use_fallback = force_fallback or (
                max_retries > 1 and attempt == max_retries - 1
            )
            provider = (
                self.fallback_provider if use_fallback
                else self.primary_provider
            )

            content, error = provider.generate_json(text, schema_json)

            if not error:
                return content, ""

            logger.warning(
                "Extraction attempt %d/%d failed for model %s",
                attempt + 1,
                max_retries,
                provider.model_name,
            )

        return None, "Max retries exceeded"
