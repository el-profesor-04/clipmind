"""Configuration, paths, and hard budget circuit breaker settings for ClipMind."""

from __future__ import annotations

import shutil
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
COLD_STORE_DIR = DATA_DIR / "cold_store"
KEYFRAMES_DIR = DATA_DIR / "keyframes"
UPLOADS_DIR = DATA_DIR / "uploads"
TEST_VIDEOS_DIR = DATA_DIR / "test_videos"
DEFAULT_DB_PATH = DATA_DIR / "clipmind.db"


# Meta Muse Ember pricing (USD per 1M tokens)
EMBER_INPUT_PER_1M_UNDER_200K = 0.10
EMBER_CACHED_INPUT_PER_1M_UNDER_200K = 0.004
EMBER_OUTPUT_PER_1M_UNDER_200K = 0.50

# Crossing 200K input tokens triples rates on muse-ember-1.0
EMBER_200K_TOKEN_THRESHOLD = 200_000
EMBER_OVER_200K_MULTIPLIER = 3.0


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Provider switch: "ember" | "mock" (plus optional "local" OpenAI-compatible override)
    model_mode: Literal["local", "ember", "mock"] = Field(
        default="ember", alias="MODEL_MODE"
    )

    # Meta Model API (muse-ember-1.0)
    meta_api_key: str = Field(default="", alias="META_API_KEY")
    meta_base_url: str = Field(
        default="https://api.meta.ai/v1", alias="META_BASE_URL"
    )
    meta_model: str = Field(default="muse-ember-1.0", alias="META_MODEL")

    # Hard budget circuit breaker (hackathon DQ at $10.00; software kill-switch at $8.50)
    hard_budget_cap_usd: float = Field(default=8.50, alias="HARD_BUDGET_CAP_USD")
    hackathon_budget_limit_usd: float = Field(
        default=10.00, alias="HACKATHON_BUDGET_LIMIT_USD"
    )

    # Optional OpenAI-compatible endpoint override
    local_base_url: str = Field(
        default="http://localhost:8080/v1", alias="LOCAL_BASE_URL"
    )
    local_api_key: str = Field(default="not-needed", alias="LOCAL_API_KEY")
    local_model: str = Field(
        default="muse-ember-1.0", alias="LOCAL_MODEL"
    )
    local_audio_mode: str = Field(
        default="native", alias="LOCAL_AUDIO_MODE"
    )

    # Storage paths
    db_path: Path = Field(default=DEFAULT_DB_PATH, alias="DB_PATH")

    # Video segmentation & indexing defaults
    segment_strategy: Literal["scene", "fixed"] = Field(
        default="scene", alias="SEGMENT_STRATEGY"
    )
    segment_min_sec: float = Field(default=15.0, alias="SEGMENT_MIN_SEC")
    segment_max_sec: float = Field(default=30.0, alias="SEGMENT_MAX_SEC")
    segment_fixed_sec: float = Field(default=25.0, alias="SEGMENT_FIXED_SEC")
    segment_overlap_sec: float = Field(default=3.0, alias="SEGMENT_OVERLAP_SEC")

    # Downscale parameters for coarse bulk indexing (cold_store keeps original quality)
    index_video_height: int = Field(default=540, alias="INDEX_VIDEO_HEIGHT")
    index_video_fps: int = Field(default=2, alias="INDEX_VIDEO_FPS")

    # Keyframe extraction
    keyframe_interval_sec: float = Field(default=2.0, alias="KEYFRAME_INTERVAL_SEC")
    phash_threshold: int = Field(default=8, alias="PHASH_THRESHOLD")

    # Hybrid retrieval (3-way RRF)
    rrf_k: int = Field(default=60, alias="RRF_K")
    rrf_weight_fts: float = Field(default=1.0, alias="RRF_WEIGHT_FTS")
    rrf_weight_text: float = Field(default=1.0, alias="RRF_WEIGHT_TEXT")
    rrf_weight_visual: float = Field(default=1.2, alias="RRF_WEIGHT_VISUAL")

    # Pure-algorithmic zero-ML feature descriptors
    text_embed_model: str = Field(
        default="classical-tfidf-hash-384d", alias="TEXT_EMBED_MODEL"
    )
    visual_embed_model: str = Field(
        default="classical-hsv-spatial-64d", alias="VISUAL_EMBED_MODEL"
    )
    use_lightweight_embeddings: bool = Field(
        default=False, alias="USE_LIGHTWEIGHT_EMBEDDINGS"
    )

    def ensure_dirs(self) -> None:
        for directory in (
            DATA_DIR,
            COLD_STORE_DIR,
            KEYFRAMES_DIR,
            UPLOADS_DIR,
            TEST_VIDEOS_DIR,
            self.db_path.parent,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings


def get_ffmpeg_bin() -> str:
    """Return path to ffmpeg executable, falling back to imageio-ffmpeg static binary."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()
