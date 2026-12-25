"""Application settings, loaded from environment variables or the .env file."""

from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# config.py lives in src/finsight/, so the project root is two folders up.
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: SecretStr
    sec_user_agent: str
    database_path: Path = PROJECT_ROOT / "data" / "finsight.duckdb"
    raw_data_dir: Path = PROJECT_ROOT / "data" / "raw"
    embedding_model: str = "gemini-embedding-2"
    embedding_dims: int = 768
    embedding_texts_per_minute: int = 90  # free tier allows ~100; raise it once billing is on

    generation_model: str = "gemini-3.5-flash-lite"
    # USD per 1M tokens, from Google's pricing page (Dec 2026). Used only for cost estimates.
    generation_input_usd_per_m: float = 0.30
    generation_output_usd_per_m: float = 2.50


@lru_cache
def get_settings() -> Settings:
    """Load settings once and reuse them everywhere."""
    return Settings()
