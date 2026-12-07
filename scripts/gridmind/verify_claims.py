"""Check that every decimal number and percentage in the RAG docs traces to a tracked results file (or a
configuration constant). Usage: ``python -m scripts.gridmind.verify_claims``. Exit code 1 lists untraced numbers."""
from __future__ import annotations

import sys

from gridmind_rag.config import load_settings
from gridmind_rag.evaluation.docs import main_verify

if __name__ == "__main__":
    sys.exit(main_verify(load_settings()))
