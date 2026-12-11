"""Typed API settings (pydantic-settings): every value comes from an environment variable ``SOLAR_API_<NAME>``
(case-insensitive), or from its default. No secret lives here: the LLM keys stay in the variables the pipeline already
reads (``GEMINI_API_KEY``, the one ``GRIDMIND_API_KEY_ENV`` names) and are never part of this object.

    SOLAR_API_ENVIRONMENT        development | staging | production (label only; shown by /ready)
    SOLAR_API_CORS_ORIGINS       comma-separated allowed origins (default: GRIDMIND_CORS_ORIGINS, else the local app)
    SOLAR_API_MAX_BODY_BYTES     largest accepted request body (413 above it)
    SOLAR_API_RATE_LIMIT_PER_MINUTE  requests per minute per client on every route except health/ready/metrics
                                     (0 disables; the /rag routes keep their own GRIDMIND_API_RPM_PER_CLIENT limiter)
    SOLAR_API_DOCS_ENABLED       serve /docs, /redoc and /openapi.json
    SOLAR_API_WRITABLE_DIRS      comma-separated directories /ready must be able to write (default: the site
                                 registry, the forecast archive, data/processed and the activity database's folder)
    SOLAR_API_BUILD_INFO_FILE    the JSON written into the image at build time (Python, libraries, git commit)
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]


class ApiSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SOLAR_API_", case_sensitive=False, extra="ignore")

    environment: str = "development"
    cors_origins: str = ""
    max_body_bytes: int = Field(1_048_576, ge=1024)
    rate_limit_per_minute: int = Field(300, ge=0)
    docs_enabled: bool = True
    writable_dirs: str = ""
    build_info_file: Path = ROOT / "BUILD_INFO.json"

    def cors_list(self) -> list[str]:
        if self.cors_origins.strip():
            return [o.strip() for o in self.cors_origins.split(",") if o.strip()]
        from gridmind_rag.config import load_settings
        return list(load_settings().cors_origins)

    def writable_list(self) -> list[Path]:
        if self.writable_dirs.strip():
            return [Path(p.strip()) for p in self.writable_dirs.split(",") if p.strip()]
        from app.components.activity import db_path
        from src.config import CFG
        return [CFG.MODELS_DIR, ROOT / "artifacts" / "live_sites", ROOT / "data" / "processed", db_path().parent]


@lru_cache(maxsize=1)
def get_settings() -> ApiSettings:
    return ApiSettings()
