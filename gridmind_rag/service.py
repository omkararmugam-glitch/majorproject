"""Facade used by the API, the Streamlit page, the LangChain tool and the evaluation.

``RagService.ask`` validates input, runs the graph, saves the trace as JSON (``Settings.trace_dir/<trace_id>.json``)
and returns the structured result. It never raises on model or network failure (the result abstains instead);
it raises ``ValueError`` only for invalid input.
"""
from __future__ import annotations

import logging
import re
import threading

from gridmind_rag.config import Settings, load_settings
from gridmind_rag.corpus import ASSET_TYPES
from gridmind_rag.graph import ARMS, run_graph
from gridmind_rag.index import load_index
from gridmind_rag.io_utils import atomic_write_json, read_json
from gridmind_rag.llm import LLMClient

log = logging.getLogger("gridmind_rag.service")
_TRACE_ID = re.compile(r"^[0-9a-f]{16}$")


ANSWER_REVISION = "direct-answers-2026-12-19-v16"


class RagService:
    def __init__(self, settings: Settings | None = None, include_poisoned: bool = False,
                 client: LLMClient | None = None):
        self.settings = settings or load_settings()
        self.include_poisoned = include_poisoned
        self.client = client or LLMClient(self.settings)
        self._lock = threading.Lock()
        self._index = None
        self._extra = None
        self.reference_status = "not loaded"

    @property
    def index(self):
        with self._lock:
            if self._index is None:
                self._index = load_index(self.settings, self.include_poisoned)
            return self._index

    @property
    def extra_indexes(self) -> dict:
        """Optional collections: ``reference`` when GRIDMIND_INCLUDE_REFERENCE_CORPUS is on and its index is built.
        A missing reference index is reported (``reference_status``), never built here (the first build is slow)."""
        with self._lock:
            if self._extra is None:
                self._extra, self.reference_status = {}, "off"
                if self.settings.include_reference_corpus:
                    from gridmind_rag.index import index_exists
                    if self.settings.reference_source == "solar_library":
                        from gridmind_rag.solar_library import SolarIndex, revision
                        self.reference_status = "solar library unavailable"
                        if revision():
                            ix = SolarIndex(self.settings)
                            self._extra["reference"] = ix
                            self.reference_status = f"{ix.manifest['n_documents']:,} solar documents"
                    elif index_exists(self.settings, "reference"):
                        self._extra["reference"] = load_index(self.settings, collection="reference",
                                                              build_if_missing=False)
                        self.reference_status = "loaded"
                    else:
                        self.reference_status = "enabled but not built: run build-index --collection reference"
                        log.warning("reference collection enabled but its index is not built")
            return self._extra

    def reload(self, rebuild: bool = False) -> dict:
        from gridmind_rag.index import build_index
        with self._lock:
            manifest = build_index(self.settings, self.include_poisoned) if rebuild else None
            self._index = load_index(self.settings, self.include_poisoned)
            self._extra = None
            return manifest or self._index.manifest

    def validate(self, question: str, asset_context: str | None, arm: str) -> tuple[str, str | None]:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")
        q = " ".join(question.split())
        if len(q) > self.settings.max_query_chars:
            raise ValueError(f"question is longer than {self.settings.max_query_chars} characters")
        if asset_context is not None:
            asset_context = asset_context.strip().lower() or None
            if asset_context and asset_context not in ASSET_TYPES:
                raise ValueError(f"asset_context must be one of {sorted(ASSET_TYPES)}")
        if arm not in ARMS:
            raise ValueError(f"arm must be one of {sorted(ARMS)}")
        return q, asset_context

    def ask(self, question: str, asset_context: str | None = None, arm: str = "full", include_trace: bool = False,
            save_trace: bool = True, audit: bool = False, request_id: str | None = None,
            active_site_id: str | None = None, history=(), on_verified_data=None) -> dict:
        """``audit=True`` writes the question, answer, citations, confidence and trace id to the audit log
        (the API and the Copilot page do; evaluation runs do not)."""
        q, ctx = self.validate(question, asset_context, arm)
        from gridmind_rag.data_agent import contextual_question
        q = contextual_question(q, active_site_id, history)
        from gridmind_rag.data_agent import classify, sites_brief
        # Site-only questions use read-only data tools. Defer the large research
        # library until a question actually requests document evidence.
        route = classify(q, sites_brief())
        extras = {} if route.get("route") == "data" else self.extra_indexes
        result, trace = run_graph(q, self.settings, self.index, self.client, ctx, arm, indexes=extras,
                                  on_verified_data=on_verified_data)
        result["answer_revision"] = ANSWER_REVISION
        if request_id:
            result["request_id"] = trace["request_id"] = request_id
        if save_trace:
            try:
                atomic_write_json(self.settings.trace_dir / f"{trace['trace_id']}.json", trace)
            except OSError as exc:                       # a trace that cannot be saved must not lose the answer
                log.warning("trace not saved: %s", type(exc).__name__)
                result["trace_saved"] = False
            from gridmind_rag import tracing  # one JSONL line per run (data/rag_traces/runs.jsonl)
            if not tracing.append(tracing.build(result, trace, self.settings), self.settings):
                result["run_logged"] = False
        if audit:
            from gridmind_rag import audit as audit_log
            result["audit_logged"] = audit_log.record(self.settings, result, request_id)
        if include_trace:
            result["trace"] = trace
        return result

    def trace(self, trace_id: str) -> dict | None:
        if not _TRACE_ID.match(trace_id or ""):
            return None
        return read_json(self.settings.trace_dir / f"{trace_id}.json")

    def source(self, chunk_id: str) -> dict | None:
        ch = self.index.chunk(chunk_id)
        for ix in ([] if ch is not None else self.extra_indexes.values()):
            ch = ix.chunk(chunk_id)
            if ch is not None:
                break
        if ch is None:
            return None
        return {"chunk_id": ch["chunk_id"], "text": ch["text"], "clauses": ch["clauses"], "tokens": ch["tokens"],
                "metadata": ch["meta"]}
