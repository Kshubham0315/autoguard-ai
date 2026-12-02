from functools import lru_cache
from typing import List
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = "AutoGuard AI"
    APP_ENV: str = "development"
    DEBUG: bool = True
    API_V1_PREFIX: str = "/api/v1"

    SECRET_KEY: str = "autoguard-dev-secret-key-change-in-production-32chars"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 720
    EMERGENCY_STOP: bool = False

    DATABASE_URL: str = "sqlite:///./autoguard.db"
    ARTIFACTS_DIR: str = "./artifacts"
    MLFLOW_TRACKING_URI: str = "file:./mlruns"

    LLM_PROVIDER: str = "deterministic"  # deterministic | openai
    LLM_MODEL: str = "gpt-4o-mini"
    OPENAI_API_KEY: str = ""

    DEFAULT_OPERATING_MODE: str = "assisted"  # observe | assisted | autonomous
    DRIFT_PSI_THRESHOLD: float = 0.20
    DRIFT_KS_ALPHA: float = 0.05
    DRIFT_JSD_THRESHOLD: float = 0.10
    MIN_PROMOTION_ACCURACY: float = 0.80
    MIN_PROMOTION_F1: float = 0.78
    MAX_PROMOTION_LATENCY_MS: float = 150.0
    COOLDOWN_SECONDS: int = 300

    CORS_ORIGINS: str = "http://localhost:5173,http://localhost:3000,http://127.0.0.1:5173"

    @property
    def cors_origins_list(self) -> List[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
