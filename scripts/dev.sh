#!/usr/bin/env bash
# The ONE way to run the app (bash / Git Bash):  bash scripts/dev.sh
#
# 1. stops whatever holds port 8501 (a stale Streamlit from an earlier run)
# 2. starts Streamlit once, on 8501 (the port comes from .streamlit/config.toml, never the command line)
# 3. prints the single address: http://localhost:8501
#
# If 8501 cannot be freed it names the process holding it and exits; it never moves to 8502.
set -u
PORT=8501
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1

holders() {
  if command -v lsof >/dev/null 2>&1; then
    lsof -nP -t -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null | sort -u
  elif command -v netstat >/dev/null 2>&1; then
    # Windows (Git Bash) netstat -ano, or Linux netstat -ltnp
    netstat -ano 2>/dev/null | awk -v p=":$PORT" '$2 ~ p"$" && $4 == "LISTENING" {print $5}' | sort -u
  fi
}

describe() {
  if command -v ps >/dev/null 2>&1 && ps -p "$1" -o pid=,comm=,args= 2>/dev/null; then return; fi
  tasklist //FI "PID eq $1" //FO LIST 2>/dev/null | grep -E "Image Name|PID" | tr '\n' ' '
  echo
}

stop() {
  kill "$1" 2>/dev/null || taskkill //PID "$1" //F >/dev/null 2>&1
}

for pid in $(holders); do
  [ "$pid" = "0" ] && continue
  echo "Stopping PID $pid holding port $PORT"
  stop "$pid"
done

for _ in $(seq 1 40); do
  [ -z "$(holders)" ] && break
  sleep 0.25
done

left="$(holders)"
if [ -n "$left" ]; then
  for pid in $left; do
    echo "Port $PORT is still held by: $(describe "$pid")"
  done
  echo "Not starting: the app runs on $PORT only. Stop that process and try again."
  exit 1
fi

# src/ edits reload too: Streamlit watches files under PYTHONPATH as well as app/
export PYTHONPATH="$ROOT"
echo "http://localhost:$PORT"
exec python -m streamlit run app/main.py
