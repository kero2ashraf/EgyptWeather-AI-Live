#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -f .env ]]; then echo 'Missing .env: configure your backend key in .env.'; exit 1; fi
if [[ "${1:-}" == 'docker' ]]; then
  docker compose up -d --build
  echo 'Dashboard: http://localhost:8502 (requires WEATHER_APP_PASSWORD in .env)'
  exit
fi
if [[ ! -x .venv311/bin/python ]]; then echo 'Missing .venv311. Create it with Python 3.11 and install requirements.txt.'; exit 1; fi
export WEATHER_SHARED_WORKER=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
worker='' ; dashboard=''
cleanup() { for pid in "$worker" "$dashboard"; do if [[ -n "$pid" ]]; then kill "$pid" 2>/dev/null || true; fi; done; wait 2>/dev/null || true; }
trap cleanup EXIT
trap 'exit 130' INT TERM
.venv311/bin/python -u app.py --weather-worker & worker=$!
.venv311/bin/python -u -X faulthandler -m streamlit run app.py --server.fileWatcherType none --server.address 127.0.0.1 --server.port 8502 & dashboard=$!
while kill -0 "$worker" 2>/dev/null && kill -0 "$dashboard" 2>/dev/null; do sleep 2; done
echo 'A service exited; stopping the stack. Review terminal logs.' >&2
exit 1
