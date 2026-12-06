#!/usr/bin/env bash
# Run on the inference pod. Serves CPT (+ optional CodeGen) via /ask RAG.
set -euo pipefail

export HF_HOME="${HF_HOME:-/workspace/hf}"
export MODEL_NAME="${MODEL_NAME:-/workspace/ckpts/cpt/last}"
export MODEL_BACKEND="${MODEL_BACKEND:-torch}"
export LOAD_MODEL="${LOAD_MODEL:-1}"
export LOAD_GENERATORS="${LOAD_GENERATORS:-mamba,codegen}"
export DEFAULT_GENERATOR="${DEFAULT_GENERATOR:-mamba}"
export PYTHONPATH="${PYTHONPATH:-/workspace/repo}"
export CORS_ORIGINS="${CORS_ORIGINS:-http://127.0.0.1:3000,http://localhost:3000,http://127.0.0.1:3001,http://localhost:3001,null,*}"

if [[ -z "${DATABASE_URL:-}" && -f /workspace/db_url.env ]]; then
  # shellcheck disable=SC1091
  set -a
  source /workspace/db_url.env
  set +a
fi

if [[ -z "${DATABASE_URL:-}" ]]; then
  echo "DATABASE_URL is required for /ask retrieve" >&2
  exit 1
fi

mkdir -p /workspace
pkill -f 'uvicorn inference.prototype_server:app' 2>/dev/null || true
pkill -f 'uvicorn inference.compare_server:app' 2>/dev/null || true
sleep 1

setsid /workspace/venv/bin/uvicorn inference.prototype_server:app \
  --host 0.0.0.0 --port 8000 \
  </dev/null >/workspace/infer.log 2>&1 &

echo "started pid=$! log=/workspace/infer.log"
echo "health: curl -sS http://127.0.0.1:8000/health"
