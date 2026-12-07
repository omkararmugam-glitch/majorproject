"""GridMind RAG evaluation: dataset build and review, retrieval-only evaluation, graph runs (ablation arms),
metrics with bootstrap confidence intervals, calibration and a TrustGate-compatible export.

Nothing in this package invents a number: every metric is computed from a saved run under ``results/rag/``.
Runs in ``--mock`` mode are saved under ``results/rag/mock/`` and labelled MOCK; they test the pipeline only and
say nothing about answer quality.
"""
