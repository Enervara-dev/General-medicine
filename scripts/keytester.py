
import time

from dotenv import load_dotenv


def run_with_fallback():
    # Load environment variables before importing the client.
    load_dotenv()

    from graphrag.config.settings import settings
    from graphrag.llm.openrouter_client import (
        DEFAULT_MODEL,
        DEFAULT_LITE_MODEL,
        OpenRouterError,
        generate_text,
    )

    if not settings.OPENROUTER_API_KEY:
        raise RuntimeError(
            "OPENROUTER_API_KEY not found in environment / .env"
        )

    models = [
        DEFAULT_MODEL,
        DEFAULT_LITE_MODEL,
    ]

    for model in models:
        print(f"Trying {model}...")

        try:
            output = generate_text(
                "Say 'API key works' and identify the model you are.",
                model=model,
            )

            if output:
                print(f"SUCCESS: {model} responded:")
                print(output)
                return

        except OpenRouterError as error:
            print(f"FAILED: {model} — {error}")

        # Brief pause before trying the fallback.
        time.sleep(1)

    raise RuntimeError(
        "All configured models failed. Check your OpenRouter API key, "
        "account credits, and model availability."
    )


if __name__ == "__main__":
    run_with_fallback()
