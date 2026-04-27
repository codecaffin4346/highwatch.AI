"""
Application configuration via pydantic-settings.
Loads from .env file and environment variables.
"""

from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── Google Drive ──────────────────────────────────────────────
    GOOGLE_APPLICATION_CREDENTIALS: str = "credentials.json"
    GOOGLE_TOKEN_PATH: str = "token.json"
    DRIVE_FOLDER_ID: Optional[str] = None
    DRIVE_AUTH_MODE: str = "service_account"  # "oauth" or "service_account"

    # ── Gemini LLM ────────────────────────────────────────────────
    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-2.0-flash"

    # ── Embedding ─────────────────────────────────────────────────
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    EMBEDDING_BATCH_SIZE: int = 64

    # ── Chunking ──────────────────────────────────────────────────
    CHUNK_SIZE: int = 2000       # characters
    CHUNK_OVERLAP: int = 200     # characters

    # ── Search ────────────────────────────────────────────────────
    TOP_K: int = 5
    SIMILARITY_THRESHOLD: float = 0.3

    # ── Paths ─────────────────────────────────────────────────────
    DATA_DIR: str = "data"
    DOCUMENTS_DIR: str = "data/documents"
    INDEX_DIR: str = "data/index"
    DB_PATH: str = "data/db/metadata.db"

    @property
    def documents_path(self) -> Path:
        p = Path(self.DOCUMENTS_DIR)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def index_path(self) -> Path:
        p = Path(self.INDEX_DIR)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def db_file(self) -> Path:
        p = Path(self.DB_PATH)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p


settings = Settings()
