#!/usr/bin/env bash
# Container smoke test through the proxy: /health, /ready, the Streamlit shell and websocket health, then the
# nine pages rendered inside the app container. Exits non-zero with the failing step.
#   BASE=http://localhost:8088 scripts/deploy/smoke.sh [compose args...]
set -euo pipefail
cd "$(dirname "$0")/../.."
BASE="${BASE:-http://localhost}"
check() { local code; code=$(curl -s -o /dev/null -w '%{http_code}' "$BASE$1"); [ "$code" = "$2" ] || { echo "FAIL $1 -> $code (want $2)"; exit 1; }; echo "ok   $1 -> $code"; }
check /api/v1/health 200
check /api/v1/ready 200
check / 200
check /_stcore/health 200
# Streamlit runs over a websocket: the proxy must answer the upgrade with 101.
ws=$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 -H 'Connection: Upgrade' -H 'Upgrade: websocket' \
  -H 'Sec-WebSocket-Version: 13' -H 'Sec-WebSocket-Key: c21va2V0ZXN0a2V5MTIzNA==' "$BASE/_stcore/stream" || true)
[ "$ws" = 101 ] || { echo "FAIL websocket upgrade /_stcore/stream -> $ws (want 101)"; exit 1; }; echo "ok   websocket /_stcore/stream -> 101"
docker compose "$@" exec -T app python - < scripts/deploy/smoke_pages.py
