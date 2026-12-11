from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parents[3] / ".env",
        extra="ignore",
    )

    gemini_api_key: str = ""
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    qdrant_collection: str = "policy_chunks"
    embedding_model: str = "gemini-embedding-001"
    embedding_batch_size: int = 32
    embedding_max_retries: int = 5
    generation_model: str = "gemini-3.5-flash-lite"
    demo_paused: bool = False
    tau_low: float = 0.31
    tau_high: float = 0.45
    ambiguity_delta: float = 0.05


settings = Settings()
