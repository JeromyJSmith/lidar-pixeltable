"""
config.py — centralised settings via pydantic-settings.
All values are loaded from environment / .env file.
"""
from __future__ import annotations

from pathlib import Path
from typing import List

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Pixeltable ────────────────────────────────────────────────────────────
    pixeltable_home: Path = Field(default=Path("~/.pixeltable"))
    pixeltable_db_url: str = Field(default="")
    pixeltable_media_root: Path = Field(default=Path("./media"))

    # ── Database ──────────────────────────────────────────────────────────────
    duckdb_path: Path = Field(default=Path("./data/lidar.duckdb"))
    postgres_url: str = Field(default="")
    postgis_schema: str = Field(default="public")

    # ── Storage ───────────────────────────────────────────────────────────────
    data_dir: Path = Field(default=Path("./data"))
    pointcloud_dir: Path = Field(default=Path("./data/pointclouds"))
    potree_output_dir: Path = Field(default=Path("./potree/output"))
    static_dir: Path = Field(default=Path("./static"))

    # ── API ───────────────────────────────────────────────────────────────────
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)
    api_reload: bool = Field(default=True)
    api_log_level: str = Field(default="info")
    cors_origins: List[str] = Field(
        default=["http://localhost:3000", "http://localhost:5173"]
    )

    # ── AI / Embeddings ───────────────────────────────────────────────────────
    anthropic_api_key: str = Field(default="")
    openai_api_key: str = Field(default="")
    openrouter_api_key: str = Field(default="")
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2"
    )

    # ── Potree ────────────────────────────────────────────────────────────────
    potree_converter_bin: Path = Field(
        default=Path("/usr/local/bin/PotreeConverter")
    )

    # ── LiDAR Processing ──────────────────────────────────────────────────────
    default_crs: str = Field(default="EPSG:4326")
    target_crs: str = Field(default="EPSG:3857")
    max_chunk_size: int = Field(default=1_000_000)
    voxel_size: float = Field(default=0.1)
    ground_classification_class: int = Field(default=2)

    @field_validator("pixeltable_home", "data_dir", "pointcloud_dir",
                     "potree_output_dir", "static_dir", "pixeltable_media_root",
                     mode="after")
    @classmethod
    def _expand_and_ensure(cls, v: Path) -> Path:
        p = v.expanduser().resolve()
        p.mkdir(parents=True, exist_ok=True)
        return p


# Singleton — import and use anywhere
settings = Settings()
