"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict

# Resolve repository root: .../rag-verification-calibration
REPO_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Centralized VeriRAG backend settings."""

    model_config = SettingsConfigDict(
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "VeriRAG API"
    app_version: str = "1.0.0"
    environment: str = "development"
    log_level: str = "INFO"

    # Paths (relative to repo root by default)
    repo_root: str = str(REPO_ROOT)
    results_dir: str = str(REPO_ROOT / "results")
    models_dir: str = str(REPO_ROOT / "models")
    research_dir: str = str(REPO_ROOT / "research")

    # Fine-tuned model checkpoint configuration
    # Can be a local directory (e.g., models/deberta-v3-ragtruth) or a Hugging Face repo ID
    model_path: str = ""
    hf_model_repo: str = ""
    model_seed: str = "42"
    max_seq_length: int = 512
    default_temperature: float = 1.6772661099928385
    device_preference: str = "auto"  # 'auto', 'cpu', 'cuda'

    # Database (SQLite for local dev, PostgreSQL URL for production)
    database_url: str = f"sqlite:///{(REPO_ROOT / 'backend' / 'verirag.db').as_posix()}"

    # Security / CORS / Rate limiting / Limits
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000"
    max_input_chars: int = 20000
    rate_limit_per_minute: int = 120
    store_history_default: bool = False

    # Research paper metadata
    github_repo_url: str = "https://github.com/Adarshdixit80/rag-verification-calibration"

    @property
    def cors_origin_list(self) -> List[str]:
        """Parse comma-separated CORS origins."""
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def resolved_database_url(self) -> str:
        """Resolve relative SQLite paths against repo_root regardless of working directory."""
        url = self.database_url
        if url.startswith("sqlite:///./"):
            rel = url[len("sqlite:///./"):]
            abs_path = (Path(self.repo_root).resolve() / rel).resolve()
            abs_path.parent.mkdir(parents=True, exist_ok=True)
            return f"sqlite:///{abs_path.as_posix()}"
        return url

    @property
    def resolved_results_dir(self) -> Path:
        return Path(self.results_dir).resolve()

    @property
    def resolved_models_dir(self) -> Path:
        return Path(self.models_dir).resolve()

    @property
    def resolved_research_dir(self) -> Path:
        return Path(self.research_dir).resolve()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings singleton."""
    return Settings()
