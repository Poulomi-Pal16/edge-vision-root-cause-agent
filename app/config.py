"""Application configuration loaded via pydantic-settings."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed configuration settings for the Edge Vision & Root-Cause Agent service."""

    GEMINI_API_KEY: str = ""
    MODEL_NAME: str = "gemini-3.8-flash"
    DB_PATH: str = "data/telemetry.db"
    DATA_DIR: str = "data/frames"
    SOP_PATH: str = "sop_manual.md"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()


settings = get_settings()
