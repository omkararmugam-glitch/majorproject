"""``kb status`` (counts as JSON, also read by the RAG page) and ``kb report`` (writes docs/KB_REPORT.md).

Every number comes from kb/manifest.csv, kb/skipped.csv, the collectors' state files and the index manifest. The
document count is the number of real (non-synthetic) rows with status ``accepted``: each passed extraction, the
language and length checks, and exact and near dedupe, so a duplicate or an unreadable file can never count.
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import UTC, datetime

from gridmind_rag.config import PROJECT_ROOT
from gridmind_rag.io_utils import atomic_write_text, read_json

from . import KB_DIR, STATE_DIR, index_dir
from . import manifest as M
from . import quality as Q

TARGET = 1000


def _skip_reason(status: str) -> str:
    return status.split(":", 1)[1].split(" ")[0] if status.startswith("skipped:") else status


def status() -> dict:
    rows = M.read()
    real = M.real(rows)
    acc = M.accepted(rows)
    synthetic = [r for r in rows if r["synthetic"] == "true"]
    idx = read_json(index_dir() / "manifest.json", {}) or {}
    collectors = {}
    for p in sorted(STATE_DIR.glob("*.json")):
        st = read_json(p, {}) or {}
        name = p.stem
        cand = [r for r in real if r["collector"] == name]
        collectors[name] = {
            "requests_ok": st.get("stats", {}).get("requests_ok", 0),
            "requests_failed": st.get("stats", {}).get("requests_failed", 0),
            "candidates": len(cand),
            "downloaded_or_later": sum(
                r["status"] not in ("candidate",) and not r["status"].startswith("skipped:download") for r in cand
            ),
            "accepted": sum(r["status"] == "accepted" for r in cand),
        }
    skipped = M.read_skipped()
    return {
        "documents_accepted_real_unique": len(acc),
        "target": TARGET,
        "target_met": len(acc) >= TARGET,
        "manifest_rows": len(rows),
        "real_rows": len(real),
        "synthetic_rows": len(synthetic),
        "status": dict(Counter(_skip_reason(r["status"]) for r in real)),
        "chunks": idx.get("n_chunks"),
        "index_documents": idx.get("n_documents"),
        "index_built_at": idx.get("built_at"),
        "corpus_hash": idx.get("content_hash"),
        "embedder": idx.get("embedder"),
        "by_publisher": dict(Counter(r["publisher"] or "unknown" for r in acc).most_common(25)),
        "by_domain": dict(Counter(r["domain"] or "unknown" for r in acc)),
        "by_year": dict(sorted(Counter(r["year"] or "unknown" for r in acc).items())),
        "by_tier": dict(Counter(r["tier"] or "unknown" for r in acc)),
        "by_licence": dict(Counter(r["licence"] or "unknown" for r in acc)),
        "by_region": dict(Counter(r["region"] or "unknown" for r in acc)),
        "by_collector": collectors,
        "skipped_total": len(skipped),
        "skipped_by_reason": dict(Counter(_reason_key(s) for s in skipped).most_common()),
        "thresholds": {
            "near_duplicate_jaccard": Q.NEAR_DUP_THRESHOLD,
            "minhash_permutations": Q.NUM_PERM,
            "shingle_words": Q.SHINGLE,
            "min_words": Q.MIN_WORDS,
            "english_function_word_share": Q.EN_MIN_SHARE,
        },
    }


def _reason_key(s: dict) -> str:
    r = (s.get("reason") or "").split(" (")[0].split(":")[0].strip()
    return f"{s.get('stage')}: {r}"


def _table(d: dict, head: tuple[str, str]) -> list[str]:
    out = [f"| {head[0]} | {head[1]} |", "|---|---|"]
    out += [f"| {k} | {v} |" for k, v in d.items()]
    return out


def write_report() -> str:
    st = status()
    rows = M.read()
    acc = M.accepted(rows)
    n = st["documents_accepted_real_unique"]
    lines = (
        [
            "# Knowledge base report",
            "",
            f"Generated {datetime.now(UTC).isoformat(timespec='seconds')} from `kb/manifest.csv`, `kb/skipped.csv`, "
            "the collectors' state and the index manifest (`python -m gridmind_rag.kb report`).",
            "",
            "## Document count",
            "",
            f"- **Real, unique, accepted documents: {n}** (target {TARGET}: "
            f"{'met' if st['target_met'] else f'NOT met, {TARGET - n} short'}).",
            f"- Manifest rows: {st['manifest_rows']} ({st['real_rows']} real candidates, {st['synthetic_rows']} "
            "synthetic procedure documents, which never count).",
            f"- Chunks in the index: {st['chunks']} from {st['index_documents']} documents "
            f"(built {st['index_built_at']}, corpus hash `{(st['corpus_hash'] or '')[:16]}`).",
            "",
            "A document counts only if it passed text extraction (not scanned), the English and length checks, "
            f"exact dedupe (file and text hash) and near dedupe (MinHash, estimated Jaccard >= "
            f"{Q.NEAR_DUP_THRESHOLD}). Documents are counted, not chunks.",
            "",
            "### By licence",
            "",
        ]
        + _table(st["by_licence"], ("licence", "documents"))
        + ["", "### By publisher (top 25)", ""]
        + _table(st["by_publisher"], ("publisher", "documents"))
        + ["", "### By domain (the topic of the query that found it)", ""]
        + _table(st["by_domain"], ("domain", "documents"))
        + ["", "### By tier", ""]
        + _table(st["by_tier"], ("tier", "documents"))
        + ["", "### By region (publisher's jurisdiction)", ""]
        + _table(st["by_region"], ("region", "documents"))
        + ["", "### Status of every real candidate", ""]
        + _table(st["status"], ("status", "rows"))
        + [
            "",
            "## Collectors",
            "",
            "| collector | requests ok | requests failed | candidates | downloaded+ | accepted | acceptance |",
            "|---|---|---|---|---|---|---|",
        ]
    )
    for name, c in st["by_collector"].items():
        rate = f"{100 * c['accepted'] / c['candidates']:.0f} %" if c["candidates"] else "n/a"
        lines.append(
            f"| {name} | {c['requests_ok']} | {c['requests_failed']} | {c['candidates']} | "
            f"{c['downloaded_or_later']} | {c['accepted']} | {rate} |"
        )
    lines += ["", "## Skipped, by stage and reason", ""] + _table(st["skipped_by_reason"], ("stage: reason", "items"))
    lines += (
        ["", "The full list, one row per item with its reason, is `kb/skipped.csv`.", "", "## Known gaps", ""]
        + gaps(acc)
        + ["", "## Thresholds", ""]
        + _table(st["thresholds"], ("check", "value"))
    )
    text = "\n".join(lines) + "\n"
    atomic_write_text(PROJECT_ROOT / "docs" / "KB_REPORT.md", text)
    atomic_write_json_status(st)
    return text


def atomic_write_json_status(st: dict) -> None:
    from gridmind_rag.io_utils import atomic_write_json

    atomic_write_json(KB_DIR / "status.json", {**st, "generated_at": datetime.now(UTC).isoformat(timespec="seconds")})


def gaps(acc: list[dict]) -> list[str]:
    dom = Counter(r["domain"] for r in acc)
    total = max(len(acc), 1)
    out = []
    for d in M.DOMAINS:
        k = dom.get(d, 0)
        if k < max(15, 0.02 * total):
            out.append(f"- **{d}**: {k} documents ({100 * k / total:.1f} % of the corpus): thin coverage.")
    india = sum(r["region"] == "India" for r in acc)
    out.append(
        f"- India-specific documents: {india}. CEA and MNRE lists are built in the browser and were not "
        "collected; CERC regulation drafts and papers were."
    )
    out.append("- Thermal generation, nuclear and hydro were not targeted by any collector.")
    out.append("- FERC and NERC were not collected (no machine-readable publication list); see kb/skipped.csv.")
    return out


if __name__ == "__main__":
    print(json.dumps(status(), indent=1))
