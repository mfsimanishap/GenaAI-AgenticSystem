"""Application configuration loaded from environment variables."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Load and expose environment settings for the application."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    # App Configuration
    API_URL: str = "http://localhost:8000"
    DEFAULT_CUSTOMER_ID: int | None = None

    # Gemini Configuration
    GEMINI_API_KEY: str = ""

    # Postgres Configuration
    DATABASE_URL: str = ""

    # Redis configuration
    REDIS_URL: str = ""
    REDIS_HOST_URL: str = ""

    # Qdrant configuration
    QDRANT_URL: str = "http://localhost:6333"
    QDRANT_COLLECTION: str = "documents"

    # Email Configuartion
    SMTP_HOST: str = ""
    SMTP_PORT: int = 587
    SMTP_USERNAME: str = ""
    SMTP_PASSWORD: str = ""
    SENDER_EMAIL: str = ""

    PYTHONPATH: str = ""

    CHECKPOINT_DATABASE_URL: str = ""


settings = Settings()
