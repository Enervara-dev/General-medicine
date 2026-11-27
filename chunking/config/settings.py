from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Primary extraction model — prioritize entity recall and accuracy.
    model_primary: str = "openai/gpt-4o"

    # Cost-efficient fallback, accessed through OpenRouter.
    model_fallback: str = "google/gemini-2.5-flash-lite"

    storage_base_path: str = "chunking/output"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
