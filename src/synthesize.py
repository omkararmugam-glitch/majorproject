"""Answer synthesis: question + typed evidence -> structured draft (sentences, each citing evidence ids).

The LLM writes LANGUAGE over evidence that other components produced. Its constraints are stated
explicitly in the prompt: use only the supplied evidence; cite evidence ids on every factual sentence;
numbers are QUOTED, never COMPUTED — a number may be reproduced verbatim from any evidence item (DOC
included), attributed to the same subject, but no arithmetic, unit conversion, rounding, interpolation
or other derivation is allowed; say what the evidence does not cover rather than fill a gap; and reject
a false premise when the evidence contradicts it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from src.evidence import Evidence
from src.llm import LLMResult, generate

SYSTEM = """You answer questions about solar photovoltaic (PV) systems for an evidence-grounded decision-support tool.
You are given a QUESTION and a numbered list of EVIDENCE items. Each item has an id and a type:
  doc   = a passage from a vetted document (cite it for facts, definitions, mechanisms, recommendations)
  model = output of the trained PV power model (the ONLY source of predictions)
  data  = a value computed from the measured 2010 dataset
  tool  = a tool's return value
RULES (all mandatory):
1. Use ONLY the supplied evidence. Do not use outside knowledge.
2. Every sentence must cite the id(s) of the evidence that supports it. A sentence you cannot support must not be written.
3. NUMBERS ARE QUOTED, NEVER COMPUTED. You may reproduce a number exactly as it is written in any evidence item (doc, model, data or tool), attributed to the same quantity and subject the evidence attributes it to. You must never perform arithmetic, unit conversion, rounding, interpolation or any other derivation: no sums, differences, ratios, percentages, averages, re-roundings or converted units of your own.
4. If the evidence does not cover the question (or part of it), say so plainly, e.g. "The retrieved evidence does not cover X." Prefer this over filling a gap. Set "insufficient_evidence" to true when the question cannot be answered from the evidence.
5. If the question presupposes something the evidence contradicts, say that the premise is not supported AND add at least one sentence stating what the evidence actually says, citing that evidence; set "premise_contradicted" to true. A rejection without the contradicting evidence is incomplete.
6. If a model item says it returned NO prediction, do not give a number; explain why from that item.
7. Be concise: at most 6 sentences. Plain language."""

SCHEMA = {
    "type": "object",
    "properties": {
        "sentences": {"type": "array", "items": {
            "type": "object",
            "properties": {"text": {"type": "string"}, "evidence_ids": {"type": "array", "items": {"type": "string"}}},
            "required": ["text", "evidence_ids"]}},
        "insufficient_evidence": {"type": "boolean"},
        "premise_contradicted": {"type": "boolean"},
        "missing": {"type": "string", "description": "what the evidence does not cover (empty if nothing)"},
    },
    "required": ["sentences", "insufficient_evidence", "premise_contradicted", "missing"],
}


@dataclass
class Draft:
    sentences: list[dict] = field(default_factory=list)      # [{"text", "evidence_ids"}]
    insufficient_evidence: bool = False
    premise_contradicted: bool = False
    missing: str = ""
    llm: Optional[LLMResult] = None
    error: Optional[str] = None


def render_evidence(evidence: list[Evidence], max_chars: int = 1800) -> str:
    lines = []
    for e in evidence:
        body = e.content if len(e.content) <= max_chars else e.content[:max_chars] + " …"
        lines.append(f"[{e.evidence_id}] type={e.type.value} | source: {e.source_ref}\n{body}")
    return "\n\n".join(lines)


def build_prompt(question: str, evidence: list[Evidence], feedback: str = "") -> str:
    p = f"QUESTION:\n{question}\n\nEVIDENCE:\n{render_evidence(evidence) or '(none)'}\n"
    if feedback:
        p += f"\nREVISION NOTE (a verifier rejected parts of your previous answer):\n{feedback}\n"
    return p + "\nReturn JSON only."


def synthesize(question: str, evidence: list[Evidence], feedback: str = "") -> Draft:
    res = generate(build_prompt(question, evidence, feedback), system=SYSTEM, schema=SCHEMA, purpose="synthesis")
    if not res.ok or not isinstance(res.data, dict):
        return Draft(llm=res, error=res.error or "no JSON returned")
    known = {e.evidence_id for e in evidence}
    sents = []
    for s in res.data.get("sentences", []):
        text = str(s.get("text", "")).strip()
        if text:
            ids = [i for i in s.get("evidence_ids", []) if i in known]       # invented ids are dropped
            sents.append({"text": text, "evidence_ids": ids,
                          "invented_ids": [i for i in s.get("evidence_ids", []) if i not in known]})
    return Draft(sentences=sents, insufficient_evidence=bool(res.data.get("insufficient_evidence")),
                 premise_contradicted=bool(res.data.get("premise_contradicted")),
                 missing=str(res.data.get("missing", "")), llm=res)
