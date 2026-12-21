from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    app_env: str = "development"
    database_url: str = "sqlite:///./data/tarot.sqlite3"
    bot_token: str = ""
    bot_api_base: str = "https://api.telegram.org"
    telegram_proxy: str | None = None
    admin_ids: str = ""
    miniapp_url: str = "https://example.com"
    miniapp_admin_url: str = ""
    miniapp_origin: str = ""
    local_admin_enabled: bool = False
    init_data_max_age_seconds: int = 86400
    worker_token: str = ""
    backend_url: str = "http://127.0.0.1:8000"
    worker_poll_seconds: int = 3
    worker_lease_seconds: int = 180
    mock_llm: bool = True
    reading_pipeline: Literal["structured", "legacy"] = "structured"
    ollama_host: str = "http://127.0.0.1:11434"
    ollama_chat_model: str = "qwen3.5:9b"
    ollama_audit_model: str = "gemma4:12b"
    ollama_embed_model: str = "bge-m3"
    ollama_timeout_seconds: int = 900
    ollama_retries: int = 2
    temperature: float = 0.7
    structured_reading_temperature: float = 0.35
    max_interpretation_tokens: int = 3072
    ollama_num_ctx: int = 8192
    default_deck: str = "jane_austen"
    max_spread_positions: int = 14
    max_interpretation_chars: int = 2500
    enable_reversals: bool = False
    auto_send: bool = False
    lab_local_test_mode: bool = False
    lab_run_log_path: str = "data/lab_runs.jsonl"
    daily_request_limit: int = 5
    invite_only: bool = False
    invite_code: str = ""
    whitelist_ids: str = ""
    data_retention_days: int = 180

    @property
    def admins(self) -> set[int]:
        return {int(x.strip()) for x in self.admin_ids.split(",") if x.strip()}

    @property
    def whitelist(self) -> set[int]:
        return {int(x.strip()) for x in self.whitelist_ids.split(",") if x.strip()}


@lru_cache
def get_settings() -> Settings:
    return Settings()
