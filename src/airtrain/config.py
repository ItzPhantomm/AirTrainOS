"""Configuration management for AirTrain."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AirTrainSettings(BaseSettings):
    """Runtime settings loaded from environment variables and config files."""

    model_config = SettingsConfigDict(
        env_prefix="AIRTRAIN_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    home_dir: Path = Field(
        default_factory=lambda: Path(os.environ.get("AIRTRAIN_HOME", "~/.airtrain")).expanduser()
    )
    proxy_host: str = "127.0.0.1"
    proxy_port: int = 8787

    # Upstream API bases
    anthropic_base_url: str = "https://api.anthropic.com"
    gemini_base_url: str = "https://generativelanguage.googleapis.com"
    openai_base_url: str = "https://api.openai.com"

    # Autonomy & daemon settings
    autonomy_mode: Literal["full", "guided", "off"] = "full"
    research_interval_minutes: int = 180
    dream_interval_minutes: int = 60
    train_interval_minutes: int = 360
    max_daily_tokens: int = 250_000
    max_research_jobs_per_cycle: int = 5
    max_injected_tokens: int = 1800

    # Critic / evaluator driver settings
    critic_provider: str = "auto"  # auto | anthropic | gemini | openai | cli_claude | cli_gemini | cli_opencode | heuristic
    critic_model: str = ""
    embedding_backend: Literal["tfidf", "gemini", "openai", "fastembed"] = "tfidf"

    # Optional provider keys read directly when not prefixed with AIRTRAIN_
    anthropic_api_key: str = Field(default_factory=lambda: os.environ.get("ANTHROPIC_API_KEY", ""))
    gemini_api_key: str = Field(default_factory=lambda: os.environ.get("GEMINI_API_KEY", ""))
    openai_api_key: str = Field(default_factory=lambda: os.environ.get("OPENAI_API_KEY", ""))

    def model_post_init(self, __context: Any) -> None:
        cfg_file = self.home_dir / "config.json"
        if cfg_file.exists():
            try:
                data = json.loads(cfg_file.read_text(encoding="utf-8"))
                if "AIRTRAIN_AUTONOMY_MODE" not in os.environ and data.get("autonomy_mode") in ("full", "guided", "off"):
                    self.autonomy_mode = data["autonomy_mode"]
            except Exception:
                pass

    @property
    def db_path(self) -> Path:
        return self.home_dir / "airtrain.db"

    @property
    def vault_dir(self) -> Path:
        return self.home_dir / "vault"

    @property
    def diary_dir(self) -> Path:
        return self.vault_dir / "diary"

    @property
    def capsules_dir(self) -> Path:
        return self.vault_dir / "capsules"

    def ensure_dirs(self) -> None:
        self.home_dir.mkdir(parents=True, exist_ok=True)
        self.vault_dir.mkdir(parents=True, exist_ok=True)
        self.diary_dir.mkdir(parents=True, exist_ok=True)
        self.capsules_dir.mkdir(parents=True, exist_ok=True)
