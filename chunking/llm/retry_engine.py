import hashlib
import json
import logging
from typing import Optional
from chunking.llm.client import LLMEngine
from chunking.validators.schema_validator import OutputValidator
from chunking.schemas.models import ExtractedClinicalData

logger = logging.getLogger(__name__)

class ExtractionWithRetry:
    def __init__(self):
        self.llm = LLMEngine()
        self.validator = OutputValidator()

    def run(self, text: str) -> Optional[ExtractedClinicalData]:
        schema = ExtractedClinicalData.model_json_schema()
        schema_str = json.dumps(schema)

        max_retries = 2


        error_category = "unknown"
        prompt_text = text

        for attempt in range(max_retries):
            force_fallback = (attempt == max_retries - 1)
            raw_output, llm_err = self.llm.extract_structured_data(
                prompt_text,
                schema_str,
                max_retries=1,
                force_fallback=force_fallback,
            )
            if llm_err:


                error_category = "provider"
                continue

            try:
                structured_data = self.validator.validate(raw_output)
                return structured_data
            except ValueError as e:


                error_category = "validation"
                prompt_text = f"""
ORIGINAL TEXT:
{text}

PREVIOUS BAD OUTPUT:
{raw_output}

VALIDATION ERROR REASON:
{e}

Retry extraction and correct the JSON to pass strict validation rules above.
"""

        # Log safe diagnostics only. Never persist medical text or model output.
        block_id = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
        logger.error(
            "Clinical extraction failed after %d attempts. "
            "Block ID: %s. Error category: %s",
            max_retries,
            block_id,
            error_category,
        )

        return None
