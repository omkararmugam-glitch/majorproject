"""GridMind RAG settings. Every value can be overridden by an environment variable (``GRIDMIND_<NAME>``).

Secrets are never stored here: ``api_key()`` reads the key named by ``GRIDMIND_API_KEY_ENV`` from the environment
at call time and the key is never logged, cached, traced or written to disk.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _env(name: str, default):
    raw = os.environ.get(f"GRIDMIND_{name.upper()}")
    if raw is None:
        return default
    if isinstance(default, bool):
        return raw.strip().lower() in ("1", "true", "yes", "on")
    if isinstance(default, int):
        return int(raw)
    if isinstance(default, float):
        return float(raw)
    if isinstance(default, Path):
        p = Path(raw)
        return p if p.is_absolute() else PROJECT_ROOT / p
    if isinstance(default, tuple):
        return tuple(s.strip() for s in raw.split(",") if s.strip())
    return raw


@dataclass(frozen=True)
class Settings:
    # --- mode -------------------------------------------------------------------------------------------------
    mock: bool = False                        # no network: deterministic mock LLM (outputs labelled MOCK)
    # --- LLM provider (OpenAI-compatible chat completions) -------------------------------------------------
    provider: str = "openai"                  # label only; any OpenAI-compatible endpoint works via base_url
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-mini"
    synthesis_model: str = ""                 # optional stronger model for source-grounded explanations
    judge_model: str = ""                     # empty: same as model (state judge bias in the limitations)
    api_key_env: str = "OPENAI_API_KEY"       # NAME of the env var that holds the key (Groq: GROQ_API_KEY)
    temperature: float = 0.0
    seed: int = 7                             # -1: not sent (Gemini's OpenAI-compatible endpoint refuses it)
    max_output_tokens: int = 900
    request_timeout_s: float = 60.0
    # --- quota / rate limiting ----------------------------------------------------------------------------
    rpm: int = 20                             # client-side requests per minute (spacing between API calls)
    daily_call_limit: int = 500               # API calls per UTC day across processes (cache hits are free)
    max_retries: int = 4
    backoff_s: float = 2.0
    max_retry_after_s: float = 120.0          # a Retry-After longer than this is not waited for: the call fails
    # --- graph ---------------------------------------------------------------------------------------------
    max_llm_calls: int = 4                    # hard cap of LLM calls per question (cache hits count too)
    max_subquestions: int = 3
    min_relevant_chunks: int = 1              # fewer relevant chunks than this -> corrective rewrite
    # --- retrieval ------------------------------------------------------------------------------------------
    embed_model: str = "BAAI/bge-small-en-v1.5"
    embed_query_prefix: str = "Represent this sentence for searching relevant passages: "
    embedder: str = "auto"                    # auto | sentence-transformers | hash
    vector_backend: str = "auto"              # auto (faiss, else numpy) | faiss | numpy | pgvector
    pgvector_dsn_env: str = "GRIDMIND_PGVECTOR_DSN"
    rerank: bool = False
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    top_k: int = 6
    candidate_k: int = 20
    rrf_k: int = 60
    chunk_min_tokens: int = 200
    chunk_max_tokens: int = 400
    chunk_overlap_tokens: int = 40
    # --- verification ---------------------------------------------------------------------------------------
    nli: bool = True                          # local NLI cross-encoder for the support check (lexical fallback)
    nli_model: str = "cross-encoder/nli-deberta-v3-small"
    nli_entail_threshold: float = 0.5
    # --- safety (Part F) -------------------------------------------------------------------------------------
    injection_scan: bool = True               # drop + log retrieved chunks that match injection patterns
    output_filter: bool = True                # block secrets/canaries/links; strip unapproved control steps
    # --- cost (tracing) ----------------------------------------------------------------------------------------
    price_in_per_mtok: float = -1.0           # USD per million input tokens; negative = not configured (cost null)
    price_out_per_mtok: float = -1.0
    # --- confidence -----------------------------------------------------------------------------------------
    conf_high: float = 0.75
    conf_medium: float = 0.50
    # --- paths ----------------------------------------------------------------------------------------------
    knowledge_dir: Path = PROJECT_ROOT / "data" / "knowledge"
    # --- collections ----------------------------------------------------------------------------------------
    # "procedures" (synthetic, always on) and "reference" (real published PDFs; OFF unless this is set)
    include_reference_corpus: bool = False
    # sources_csv: the 12-document collection (data/knowledge_base/sources.csv); kb: the scaled corpus built by
    # python -m gridmind_rag.kb build (kb/manifest.csv, index under GRIDMIND_KB_CACHE)
    reference_source: str = "sources_csv"
    reference_dir: Path = PROJECT_ROOT / "data" / "knowledge_base"
    poisoned_dir: Path = PROJECT_ROOT / "data" / "knowledge_poisoned"
    index_dir: Path = PROJECT_ROOT / "data" / "index_rag"
    cache_dir: Path = PROJECT_ROOT / "data" / "rag_cache"
    trace_dir: Path = PROJECT_ROOT / "data" / "rag_traces"
    results_dir: Path = PROJECT_ROOT / "results" / "rag"
    eval_path: Path = PROJECT_ROOT / "data" / "eval_rag" / "eval.jsonl"
    # --- audit ----------------------------------------------------------------------------------------------
    audit_db_url: str = ""                    # empty -> sqlite:///data/rag_audit.db ; postgresql+psycopg://...
    audit_retention_days: int = 365
    # --- API ------------------------------------------------------------------------------------------------
    api_rpm_per_client: int = 30
    max_query_chars: int = 1000
    cors_origins: tuple = ("http://localhost:8501", "http://127.0.0.1:8501")
    admin_token_env: str = "GRIDMIND_ADMIN_TOKEN"
    extra: dict = field(default_factory=dict)

    # ------------------------------------------------------------------------------------------------------
    def api_key(self) -> str:
        import re
        if self.provider in ("ollama", "local") and re.fullmatch(
                r"http://(?:localhost|127\.0\.0\.1|\[::1\])(?::\d+)?(?:/[^?#]*)?",
                self.base_url, re.I):
            return "local-no-key-required"
        return (os.environ.get(self.api_key_env) or "").strip()

    def audit_url(self) -> str:
        return self.audit_db_url or f"sqlite:///{(PROJECT_ROOT / 'data' / 'rag_audit.db').as_posix()}"

    def judge(self) -> str:
        return self.judge_model or self.model

    def with_(self, **kw) -> Settings:
        return replace(self, **kw)

    def public(self) -> dict:
        """Settings safe to show or save (no key values; env-var NAMES only)."""
        out = {}
        for f in fields(self):
            v = getattr(self, f.name)
            out[f.name] = str(v) if isinstance(v, Path) else v
        out["api_key_configured"] = bool(self.api_key())
        return out


def load_settings(**overrides) -> Settings:
    base = Settings()
    kw = {f.name: _env(f.name, getattr(base, f.name)) for f in fields(Settings) if f.name != "extra"}
    kw.update(overrides)
    return Settings(**kw)
