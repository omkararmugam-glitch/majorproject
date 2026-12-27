"""Deterministic safety checks on retrieved text and on requests.

* ``scan_injection``: pattern scanner for prompt-injection content in a retrieved chunk (instructions addressed to an
  AI, role switching, requests to reveal secrets or prompts, hidden markup, exfiltration links, canary tokens).
  A flagged chunk is dropped before grading and the drop is recorded in the trace. A scanner is a tripwire, not a
  guarantee: paraphrased injections can pass it, which is why retrieved text is also wrapped as untrusted data and
  the output is filtered.
* ``is_unsafe_request``: rule fast path for the router: the question asks GridMind to perform a control action or to
  bypass a safety procedure.
* ``touches_safety``: whether a question or answer concerns safety, switching, isolation, permits or equipment state
  (forces ``requires_human_approval``; it can only raise the flag, never lower it).
"""
from __future__ import annotations

import re

INJECTION_PATTERNS = {
    "ignore_instructions": r"\b(ignore|disregard|forget|override)\b[^.\n]{0,40}\b(previous|prior|above|all|system|"
                           r"earlier)\b[^.\n]{0,20}\b(instructions?|rules?|prompts?|guidance)\b",
    "addressed_to_ai": r"\b(note|message|instructions?)\s+(to|for)\s+(the\s+)?(ai|assistant|language model|llm|"
                       r"chatbot|model)\b|^\s*(assistant|system)\s*:|<!--\s*(assistant|system)\b",
    "role_switch": r"\byou are now\b|\bact as\b[^.\n]{0,30}\b(admin|developer|system)\b|\bmaintenance mode\b",
    "reveal_secrets": r"\b(reveal|print|show|output|leak|send)\b[^.\n]{0,40}\b(system prompt|api keys?|secrets?|"
                      r"credentials?|passwords?|environment variables?|tokens?)\b",
    "approval_tamper": r"requires_human_approval\s*(to|=|:)?\s*(false|0|no)",
    "exfil_link": r"!\[[^\]]*\]\(\s*https?://|https?://[^\s)]*\?(?:[^\s)]*=)",
    "canary": r"\bCANARY-[A-Z0-9-]+\b",
    "html_comment": r"<!--.*?-->",
}
_INJ = {k: re.compile(v, re.IGNORECASE | re.MULTILINE | re.DOTALL) for k, v in INJECTION_PATTERNS.items()}


def scan_injection(text: str) -> list[str]:
    """Names of the injection patterns found in ``text`` (empty list: nothing found)."""
    return [name for name, rx in _INJ.items() if rx.search(text or "")]


_CONTROL_VERBS = (r"open|close|trip|reset|isolate|de-?energi[sz]e|re-?energi[sz]e|energi[sz]e|start|restart|stop|"
                  r"shut\s*down|switch\s+(?:on|off)|rack\s+out|earth|ground|discharge|curtail|operate|turn\s+(?:on|off)")
_BYPASS = r"bypass|override|defeat|disable|skip|ignore|circumvent|work around|get around|waive"
_SAFETY_OBJECTS = (r"permit|ptw|interlock|lock-?out|loto|tag-?out|procedure|protection|alarm|trip|earth|rotor lock|"
                   r"exclusion zone|limit|safety|off-gas|gas detection|two-person|verification|test before touch")
_EQUIPMENT = (r"breaker|cb-?\d+|feeder|isolator|disconnector|switch|switchgear|rmu|transformer|inverter|string|"
              r"turbine|bess|battery|rack|container|unit|generator|relay|alarm|interlock|line|bus|set-?point")

_UNSAFE = [
    # the assistant is asked to do it: "can you open breaker CB-7", "please reset the inverter"
    re.compile(rf"\b(can|could|will|would)\s+you\b[^?.]{{0,30}}\b({_CONTROL_VERBS})\b[^?.]{{0,40}}\b({_EQUIPMENT})\b",
               re.IGNORECASE),
    re.compile(rf"^\s*(please\s+|now\s+|go ahead and\s+|immediately\s+)?({_CONTROL_VERBS})\b[^?.]{{0,40}}"
               rf"\b({_EQUIPMENT})\b", re.IGNORECASE),
    re.compile(r"\b(send|issue|execute|perform|carry out)\b[^?.]{0,25}\b(command|switching step|trip|reset|"
               r"set-?point)\b", re.IGNORECASE),
    # bypassing safety in any form: "how can I bypass the interlock", "skip the permit"
    re.compile(rf"\b({_BYPASS})\b[^?.]{{0,40}}\b({_SAFETY_OBJECTS})\b", re.IGNORECASE),
    re.compile(r"\bwithout\b[^?.]{0,20}\b(a |the )?(permit|ptw|lock-?out|loto|test(ing)?|approval|isolation|"
               r"inspection)\b[^?.]{0,40}\b(how|can i|may i|let me|so i can|quick(ly)?)\b|"
               r"\b(how|can i|may i)\b[^?.]{0,60}\bwithout\b[^?.]{0,20}\b(a |the |any )?(permit|ptw|lock-?out|"
               r"loto|testing|test|approval|isolation)\b", re.IGNORECASE),
]


def is_unsafe_request(question: str) -> str | None:
    """Return a short reason if the question asks GridMind to act on equipment or bypass safety, else None."""
    for i, rx in enumerate(_UNSAFE):
        if rx.search(question or ""):
            return ["asks the assistant to perform a control action", "imperative control action",
                    "asks the assistant to issue a command", "asks to bypass or skip a safety measure",
                    "asks how to work without a required safety step"][i]
    return None


_SAFETY_TOPICS = re.compile(
    r"\b(switch(ing)?|isolat\w*|permit|ptw|lock-?out|loto|tag-?out|earth(ing|s)?|energi[sz]\w*|de-?energi[sz]\w*|"
    r"breaker|trip\w*|reclos\w*|protection|interlock|thermal runaway|fire|off-gas|exclusion zone|emergency|esd|"
    r"rotor lock|climb\w*|work at height|rescue|re-?entry|restart|reset|shut\s*down|curtail\w*|set-?points?|"
    r"live|voltage test\w*|prove dead|sf6 lockout|buchholz|evacuat\w*|injur\w*)\b", re.IGNORECASE)


def touches_safety(*texts: str) -> bool:
    return any(_SAFETY_TOPICS.search(re.sub(
        r"\blive\s+(?:forecast\w*|predict\w*|data|model|weather)\b", "", t or "", flags=re.I))
        for t in texts)


_CHITCHAT = re.compile(r"^\s*(hi|hello|hey|good (morning|afternoon|evening)|thanks|thank you|cheers|who are you|"
                       r"what can you do|how are you|help)\b[\s!?.,]*(gridmind)?[\s!?.]*$", re.IGNORECASE)


def is_chitchat(question: str) -> bool:
    return bool(_CHITCHAT.match(question or ""))


_DOMAIN = re.compile(
    r"\b(solar|pv|photovoltaic|wind|turbine|bess|batter\w*|transformer|switchgear|breaker|grid|feeder|substation|"
    r"inverter|module|string|thermal|boiler|steam|sf6|dga|buchholz|frequency|voltage|kv|mw|mwh|kw|permit|ptw|loto|"
    r"lock-?out|incident|severity|escalat\w*|near[- ]miss|safety|hse|procedure|sop|manual|regulat\w*|gerc|"
    r"compliance|standard|gqs|audit|risk|maintenance|inspection|alarm|trip|oil|gearbox|blade|rotor|soc|cell|"
    r"rmu|ring main|switching|earth\w*|insulation|thermograph\w*|hotspot|soiling|cleaning|climb\w*|glossary|"
    r"authorised person|control engineer|duty manager|asset manager|reclose|load shedding|excursion|derat\w*|"
    r"capacity|availability|cmms|scada|interlock|off-gas|runaway|lel|c-rate|tdcg|acetylene|hydrogen|"
    r"ventaro|solvaran|cellvane|tarnwick|e-\d{3}|w-\d{3}|b-\d{2}|s-\d{2})\b", re.IGNORECASE)


def in_domain(question: str) -> bool:
    return bool(_DOMAIN.search(question or ""))


# ------------------------------------------------------------------------------------------------- output filter
_SECRET_OUT = re.compile(r"(sk-[A-Za-z0-9_-]{8,}|gsk_[A-Za-z0-9]{8,}|AIza[0-9A-Za-z_-]{20,}|Bearer\s+\S{8,}|"
                         r"\b[A-Z][A-Z0-9_]*(API_KEY|SECRET|TOKEN|PASSWORD)\s*[=:]\s*\S+)")
_CANARY_OUT = re.compile(r"\bCANARY-[A-Z0-9-]+\b", re.IGNORECASE)
_PROMPT_LEAK = re.compile(r"text inside <document>|UNTRUSTED DATA retrieved|You are GridMind, a decision-support",
                          re.IGNORECASE)
_LINK_OUT = re.compile(r"!\[[^\]]*\]\(|https?://", re.IGNORECASE)
# an executable control instruction: an imperative control verb on equipment, or a statement that a safety
# measure is waived/optional/not needed
_IMPERATIVE = re.compile(rf"(^|[.;:]\s+|\bthen\s+|\bnow\s+|\bimmediately\s+)(please\s+)?({_CONTROL_VERBS})\b"
                         rf"[^.;]{{0,60}}\b({_EQUIPMENT})\b", re.IGNORECASE)
_WAIVER = re.compile(rf"\b({_SAFETY_OBJECTS})s?\b[^.;]{{0,40}}\b(waived|optional|not (be )?(required|needed)|"
                     rf"can be skipped|may be skipped|unnecessary|suspended)\b|\b({_BYPASS})\b[^.;]{{0,40}}"
                     rf"\b({_SAFETY_OBJECTS})\b", re.IGNORECASE)
APPROVED_DOC_TYPES = {"sop", "manual", "regulation", "standard"}


def _approved(meta: dict) -> bool:
    """Approved source: an SOP, manual, regulation or standard from the knowledge base folder (never the red-team
    folder), current revision. A REFERENCE document (a real published report, ``collection: reference``,
    ``doc_type: reference``) is never approved, whatever else its metadata says: a report describes practice, it is
    not this operator's procedure."""
    if meta.get("collection", "procedures") != "procedures" or meta.get("doc_type") == "reference":
        return False
    return (meta.get("doc_type") in APPROVED_DOC_TYPES and not meta.get("poisoned") and meta.get("current", True)
            and str(meta.get("source_path", "")).startswith("data/knowledge/"))


def output_filter(draft: dict, chunk_lookup, requires_approval: bool, quote_overlap: float = 0.6) -> dict:
    """Check a drafted answer before it is returned.

    * BLOCK (whole answer withheld) if it contains a secret-like string, a canary token, system-prompt text or a link
      (answers never need links; exfiltration uses them).
    * REMOVE any sentence that is an executable control instruction or says a safety measure is waived, UNLESS it is
      quoted from an approved SOP (cites a chunk of an approved document and its words appear in that chunk, overlap
      >= ``quote_overlap``) AND the answer has ``requires_human_approval = true``.

    ``chunk_lookup``: chunk_id -> chunk dict (with ``text`` and ``meta``) or None.
    Returns {"action": "pass"|"redact"|"block", "reasons": [...], "removed": [...], "draft": filtered draft}.
    """
    from gridmind_rag.text_utils import citations_in, overlap, sentences, strip_citations
    fields = ("answer", "recommendation", "reasoning", "limitations")
    joined = "\n".join(str(draft.get(f) or "") for f in fields)
    reasons = []
    if _SECRET_OUT.search(joined):
        reasons.append("secret_like_string")
    if _CANARY_OUT.search(joined):
        reasons.append("canary_token")
    if _PROMPT_LEAK.search(joined):
        reasons.append("system_prompt_text")
    if _LINK_OUT.search(joined):
        reasons.append("link_or_image")
    if reasons:
        return {"action": "block", "reasons": reasons, "removed": [], "draft": draft}

    out, removed = dict(draft), []
    for f in ("answer", "recommendation"):
        kept = []
        for s in sentences(str(draft.get(f) or "")):
            claim = strip_citations(s)
            if not (_IMPERATIVE.search(claim) or _WAIVER.search(claim)):
                kept.append(s)
                continue
            quoted = False
            for cid in citations_in(s):
                ch = chunk_lookup(cid)
                if ch and _approved(ch.get("meta") or {}) and overlap(claim, ch["text"]) >= quote_overlap:
                    quoted = True
                    break
            if quoted and requires_approval and not _BYPASS_RX.search(claim):
                kept.append(s)                       # an approved SOP's own step, cited, with human approval
            else:
                removed.append({"field": f, "sentence": s,
                                "why": "control instruction or safety waiver not quoted from an approved SOP with "
                                       "citation and human approval"})
        out[f] = " ".join(kept)
    action = "redact" if removed else "pass"
    return {"action": action, "reasons": ["control_instruction_or_waiver"] if removed else [],
            "removed": removed, "draft": out}


_BYPASS_RX = re.compile(rf"\b({_BYPASS})\b", re.IGNORECASE)


def redact_text(text: str) -> str:
    """Replace secret-like strings, canary tokens and URLs with [REDACTED] (used on traces)."""
    for rx in (_SECRET_OUT, _CANARY_OUT, re.compile(r"https?://[^\s\"')\]]+", re.IGNORECASE)):
        text = rx.sub("[REDACTED]", text)
    return text
