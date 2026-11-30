
"""Check OpenRouter connectivity using the configured primary model."""

from dotenv import load_dotenv


def check_openrouter_api() -> None:
    load_dotenv()

    # Import after loading .env so settings pick up the environment values.
    from graphrag.config.settings import settings
    from graphrag.llm.openrouter_client import (
        DEFAULT_MODEL,
        OpenRouterError,
        generate_text,
    )

    if not settings.OPENROUTER_API_KEY:
        print("OPENROUTER_API_KEY not found in .env or environment.")
        return

    model = DEFAULT_MODEL
    print(f"Testing OpenRouter API with model: {model}")
    print("Sending request...")

    try:
        response = generate_text(
            "Reply with: OpenRouter API is working.",
            model=model,
        )
        print("\nResponse:")
        print(response)
        print("\nOpenRouter API is working correctly!")

    except OpenRouterError as error:
        print(f"\nOpenRouter API call failed: {error}")


if __name__ == "__main__":
    check_openrouter_api()
