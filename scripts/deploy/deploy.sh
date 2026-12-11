#!/usr/bin/env bash
# Deploy one image tag on the server, wait for /ready, and roll back automatically if it never gets ready.
#   scripts/deploy/deploy.sh ghcr.io/<owner>/solar-prediction:<sha>
# Env: ENV_FILE (default deploy/production.env), READY_TIMEOUT seconds (default 240), KEEP (image tags kept, 5).
# Exit 0 = new image ready. Exit 1 = it failed; the reason is printed and the previous image is running again.
set -euo pipefail
cd "$(dirname "$0")/../.."
NEW="${1:?usage: deploy.sh <image:tag>}"
ENV_FILE="${ENV_FILE:-deploy/production.env}"
READY_TIMEOUT="${READY_TIMEOUT:-240}"
KEEP="${KEEP:-5}"
HISTORY="deploy/.deploy-history"   # one image per line, newest last; rollback.sh and pruning read it
touch "$HISTORY"
dc() { docker compose --env-file "$ENV_FILE" -f docker-compose.yml -f docker-compose.prod.yml "$@"; }

ready_reason() {   # empty output = ready; otherwise why not
  dc exec -T api python -c "
import json, urllib.request, urllib.error
try:
    urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=5)
except urllib.error.HTTPError as e:
    d = json.loads(e.read() or b'{}')
    print('not ready: ' + ', '.join(k for k, v in d.get('checks', {}).items() if not v.get('ok')))
except Exception as e:
    print('unreachable: ' + type(e).__name__)
" 2>/dev/null || echo "api container not running"
}

start() {   # start <image>; returns 0 when ready within the timeout, else prints the reason
  SOLAR_IMAGE="$1" dc up -d --remove-orphans api app proxy
  local waited=0 why
  while [ "$waited" -lt "$READY_TIMEOUT" ]; do
    why=$(ready_reason); [ -z "$why" ] && return 0
    sleep 5; waited=$((waited + 5))
  done
  echo "$why"; return 1
}

PREV=$(tail -n 1 "$HISTORY")
echo "deploying $NEW (previous: ${PREV:-none})"
docker pull "$NEW" || docker image inspect "$NEW" >/dev/null   # a locally built tag also works (tests)
if why=$(start "$NEW"); then
  echo "$NEW" >> "$HISTORY"
  echo "deployed $NEW: /ready ok"
  # keep the last $KEEP distinct images, remove older ones from this host
  mapfile -t keep < <(tac "$HISTORY" | awk '!seen[$0]++' | head -n "$KEEP")
  tac "$HISTORY" | awk '!seen[$0]++' | tail -n +"$((KEEP + 1))" | while read -r old; do
    docker image rm "$old" >/dev/null 2>&1 && echo "pruned $old" || true
  done
  printf '%s\n' "${keep[@]}" | tac > "$HISTORY"
  exit 0
fi
echo "DEPLOY FAILED for $NEW: $why"
dc logs --tail 40 api app >&2 || true
if [ -n "$PREV" ] && [ "$PREV" != "$NEW" ]; then
  echo "rolling back to $PREV"
  if why2=$(start "$PREV"); then echo "rolled back: $PREV is ready"; else echo "ROLLBACK ALSO FAILED: $why2"; fi
else
  echo "no previous image recorded; nothing to roll back to"
fi
exit 1
