#!/usr/bin/env bash
# Pack the runtime bundle: the frozen models, site registry, artifacts and the data the app reads, which git does
# not track. It seeds the server's volumes (compose `seed` service) and gives CI the files the test suite needs.
# Left out: data/external (conformance downloads, 4 GB, never read at run time), and per-deployment state that
# each environment must start for itself: the databases, LLM budget/call ledgers and caches, the weather request
# ledger, privacy consent and RAG traces; and build/migration records (artifacts/build, artifacts/python314).
#   scripts/deploy/make_bundle.sh [out.tar.gz]      then upload: gh release create runtime-bundle-<date> <out>
set -euo pipefail
cd "$(dirname "$0")/../.."
out="${1:-runtime-bundle.tar.gz}"
tar --force-local -czf "$out" \
  --exclude='__pycache__' --exclude='*.pyc' --exclude='*.log' --exclude='.ready-probe-*' \
  --exclude='artifacts/sites/isolation_probe*' --exclude='artifacts/build' --exclude='artifacts/python314' \
  --exclude='data/external' --exclude='data/*.db' --exclude='data/*.db-*' \
  --exclude='data/privacy.json' --exclude='data/rag_traces' --exclude='data/rag_cache' \
  --exclude='data/processed/llm_cache' --exclude='data/processed/llm_budget.json' \
  --exclude='data/processed/llm_calls.jsonl' --exclude='data/interim/weather_requests.json' \
  artifacts data
sha=$(sha256sum "$out" | cut -d' ' -f1)
echo "$sha  runtime-bundle.tar.gz" > deploy/runtime-bundle.sha256
echo "$out  $(du -h "$out" | cut -f1)  sha256 $sha  (recorded in deploy/runtime-bundle.sha256)"
