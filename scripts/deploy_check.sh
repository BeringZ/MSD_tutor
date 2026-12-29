#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN=".venv/bin/python"
UVICORN_BIN=".venv/bin/uvicorn"
PYTEST_BIN=".venv/bin/pytest"
PORT="${CHECK_PORT:-18080}"

echo "[1/5] Checking virtualenv and dependencies..."
test -x "$PYTHON_BIN" || { echo "ERROR: .venv not found"; exit 1; }
"$PYTHON_BIN" -c "import fastapi, uvicorn, pydantic, httpx, openpyxl, numpy, jinja2, dotenv; print('imports OK')"

echo "[2/5] Running pytest unit & API tests..."
"$PYTEST_BIN" -q

echo "[3/5] Running 30-case evaluation regression gate..."
"$PYTHON_BIN" scripts/run_eval.py --mode offline --baseline eval/baseline.json

echo "[4/5] Starting ephemeral uvicorn on port ${PORT} for smoke test..."
LLM_MODE=offline "$UVICORN_BIN" app:app --host 127.0.0.1 --port "$PORT" --log-level warning &
SERVER_PID=$!
cleanup() {
  if kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

for i in $(seq 1 30); do
  if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    break
  fi
  sleep 0.5
done

echo "[5/5] Verifying live HTTP endpoints..."
HEALTH_JSON="$(curl -sf "http://127.0.0.1:${PORT}/health")"
echo "  GET /health -> ${HEALTH_JSON}"

START_JSON="$(curl -sf -X POST "http://127.0.0.1:${PORT}/api/v1/triage/start" \
  -H "Content-Type: application/json" \
  -d '{"text":"最近多尿、口渴、体重下降，还有点视力模糊"}')"
"$PYTHON_BIN" -c '
import json, sys
d = json.loads(sys.argv[1])
assert d["status"] in ("question", "result"), f"unexpected status: {d}"
assert d.get("trace", {}).get("kb_version"), "missing kb_version in trace"
assert d.get("trace", {}).get("tool_calls"), "missing tool_calls in trace"
print("  POST /api/v1/triage/start -> status={}, trace_id={}, tools={}".format(
    d["status"], d["trace_id"], len(d["trace"]["tool_calls"])
))
' "$START_JSON"

echo "[PASS] Deploy check completed successfully."
