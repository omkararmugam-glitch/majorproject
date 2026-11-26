"""Compatibility alias: the cleaning rules MOVED to ``src.cleaning.record`` (the cleaning layer).

No rule lives here. ``src.clean`` IS ``src.cleaning.record`` (the same module object), so every existing import and
monkeypatch keeps working and there is exactly one implementation.
"""
import sys

from src.cleaning import record as _record

sys.modules[__name__] = _record
