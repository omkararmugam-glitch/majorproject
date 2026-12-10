"""Record the library versions each FROZEN model was saved with: artifacts/sites/FROZEN_MODEL_VERSIONS.json.

    python scripts/build/frozen_model_versions.py           # write the record
    python scripts/build/frozen_model_versions.py --check   # exit 1 if the record no longer matches the files

The frozen models are the .joblib files of the frozen evaluation site (CFG.FROZEN_EVALUATION_SITE_ID). No model and
no sidecar is changed. Both are hash-recorded in artifacts/sites/MOVE_SHA256.json, so the versions go in this separate
record. Per model it holds:
  * sha256 of the .joblib, so the record names exactly the bytes it describes;
  * sklearn_in_pickle: every `_sklearn_version` scikit-learn wrote into the pickle when it was saved, read with
    pickletools (the pickle is never loaded); [] if the pickle holds no scikit-learn object;
  * libraries_in_pickle: the top-level packages whose classes the pickle references;
  * sidecar_library_versions: the `library_versions` block of the model's sidecar JSON, written at training time.
tests/test_frozen_model_versions.py compares this record with the installed libraries.
"""
from __future__ import annotations

import hashlib
import json
import pickletools
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "artifacts" / "sites" / "FROZEN_MODEL_VERSIONS.json"
TRACKED_LIBS = ("sklearn", "xgboost", "lightgbm", "numpy", "pandas", "scipy", "joblib", "src")


def _next_string(raw: bytes, at: int) -> str | None:
    """The string the opcodes at ``at`` push, skipping one MEMOIZE/BINPUT; None if it is not a literal string."""
    for op, arg, pos in pickletools.genops(raw[at:at + 64]):
        if op.name in ("MEMOIZE", "BINPUT", "LONG_BINPUT", "PUT"):
            continue
        return arg if isinstance(arg, str) else None
    return None


def pickle_facts(raw: bytes) -> tuple[list[str], list[str]]:
    """(every _sklearn_version stored in the file, the libraries whose classes it references), without loading it.

    A joblib file is several pickle segments with raw numpy buffers between them, so pickletools cannot walk it from
    start to end: each occurrence of the key (a SHORT_BINUNICODE opcode, 0x8c + length byte) is located in the bytes
    and only the opcode after it is decoded. A value the pickle stores once and then refers to by memo index is not
    a literal at the later occurrences; the first occurrence always is."""
    key = b"\x8c\x10_sklearn_version"
    versions, i = set(), raw.find(key)
    while i >= 0:
        try:
            v = _next_string(raw, i + len(key))
        except Exception:                                # noqa: BLE001 - a slice can cut an opcode short
            v = None
        if v:
            versions.add(v)
        i = raw.find(key, i + 1)
    libs = {lib for lib in TRACKED_LIBS if re.search(rb"[\x8c\x58]." + lib.encode() + rb"\.", raw)}
    return sorted(versions), sorted(libs)


def record() -> dict:
    from src.config import CFG
    site = CFG.FROZEN_EVALUATION_SITE_ID
    d = ROOT / "artifacts" / "sites" / site
    models = {}
    for p in sorted(d.glob("*.joblib")):
        raw = p.read_bytes()
        sk, libs = pickle_facts(raw)
        side = p.with_suffix(".json")
        lv = json.loads(side.read_text(encoding="utf-8")).get("library_versions") if side.exists() else None
        models[p.name] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw), "sklearn_in_pickle": sk,
                          "libraries_in_pickle": libs, "sidecar_library_versions": lv}
    return {"site_id": site, "source": f"artifacts/sites/{site}/*.joblib and their sidecar JSON; written by "
                                      "scripts/build/frozen_model_versions.py (no model or sidecar changed)",
            "models": models}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    rec = record()
    if "--check" in argv:
        old = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else None
        same = old is not None and old["models"] == rec["models"]
        print("up to date" if same else "FROZEN_MODEL_VERSIONS.json differs from the files")
        return 0 if same else 1
    OUT.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}: {len(rec['models'])} frozen models")
    return 0


if __name__ == "__main__":
    sys.exit(main())
