"""The knowledge copilot as a LangChain tool, for the future multi-agent layer (Knowledge, Safety and Maintenance
agents). Those agents are NOT built here.

The tool returns the same structured result as the API, including the full trace, so an agent's decision can be
audited back to the retrieved evidence. It is read-only decision support: it cannot operate equipment, and an
agent calling it must respect ``requires_human_approval`` and ``status == "abstained"``.
"""
from __future__ import annotations

from typing import Literal

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from gridmind_rag.service import RagService

TOOL_NAME = "gridmind_knowledge"
TOOL_DESCRIPTION = (
    "Look up operating procedures, equipment manuals, safety rules and compliance requirements for solar, wind, "
    "battery storage, transformer, switchgear, grid and thermal assets. Returns a cited answer, a recommendation, a "
    "confidence score, whether engineer approval is required, or a structured abstention with whom to escalate to. "
    "Never use it to operate equipment: it only returns information.")


class KnowledgeQuery(BaseModel):
    question: str = Field(description="The question in plain language", min_length=1, max_length=1000)
    asset_context: Literal["solar", "wind", "bess", "transformer", "switchgear", "grid", "thermal",
                           "general"] | None = Field(None, description="Optional asset family to focus retrieval")


def make_tool(service: RagService | None = None, include_trace: bool = True, audit: bool = True) -> StructuredTool:
    svc = service or RagService()

    def _run(question: str, asset_context: str | None = None) -> dict:
        return svc.ask(question, asset_context=asset_context, include_trace=include_trace, audit=audit)

    return StructuredTool.from_function(func=_run, name=TOOL_NAME, description=TOOL_DESCRIPTION,
                                        args_schema=KnowledgeQuery, return_direct=False)
