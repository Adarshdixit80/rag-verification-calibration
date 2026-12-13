#!/usr/bin/env bash
# ==============================================================================
# VeriRAG — All-in-One Management Script (Git Bash / WSL / Linux / macOS)
# Usage: ./verirag.sh <command> [args]
# ==============================================================================

set -euo pipefail

# Resolve repository root regardless of current working directory
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_DIR="$ROOT_DIR/backend"
FRONTEND_DIR="$ROOT_DIR/frontend"
VENV_DIR="$ROOT_DIR/.venv"

BACKEND_HOST="${BACKEND_HOST:-127.0.0.1}"
BACKEND_PORT="${BACKEND_PORT:-8000}"
FRONTEND_PORT="${FRONTEND_PORT:-5173}"

# Pick the right Python interpreter (prefer local venv if present)
get_python() {
  if [[ -x "$VENV_DIR/Scripts/python.exe" ]]; then
    echo "$VENV_DIR/Scripts/python.exe"
  elif [[ -x "$VENV_DIR/bin/python" ]]; then
    echo "$VENV_DIR/bin/python"
  elif command -v python3 >/dev/null 2>&1; then
    command -v python3
  else
    command -v python
  fi
}

PYTHON_BIN="$(get_python)"

# Helper to activate venv if it exists
activate_venv() {
  if [[ -f "$VENV_DIR/Scripts/activate" ]]; then
    # shellcheck disable=SC1091
    source "$VENV_DIR/Scripts/activate"
  elif [[ -f "$VENV_DIR/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "$VENV_DIR/bin/activate"
  fi
}

cmd_help() {
  cat <<EOF
VeriRAG Management Script

Usage:
  ./verirag.sh <command> [options]

Commands:
  setup                     Create .venv, install backend & frontend deps, create .env
  start                     Start both backend API and frontend dev server (Ctrl+C stops both)
  backend                   Start only the FastAPI backend (http://$BACKEND_HOST:$BACKEND_PORT)
  frontend                  Start only the Vite frontend   (http://localhost:$FRONTEND_PORT)
  test                      Run backend pytest and frontend vitest suites
  test-backend              Run only backend pytest suite
  test-frontend             Run only frontend vitest suite
  build                     Build frontend for production (tsc && vite build)
  health                    Check backend /api/health and /api/model/status
  import-model <src> [--hf] Import fine-tuned DeBERTa-v3 checkpoint (local path or HF repo)
  docker-up                 Build and start containers with Docker Compose
  docker-down               Stop and remove Docker Compose containers
  help                      Show this help message

Examples:
  ./verirag.sh setup
  ./verirag.sh start
  ./verirag.sh import-model /path/to/kaggle_checkpoint
  ./verirag.sh import-model your-org/deberta-v3-ragtruth --hf
  ./verirag.sh test
EOF
}

cmd_setup() {
  echo "[1/4] Checking .env file..."
  if [[ ! -f "$ROOT_DIR/.env" && -f "$ROOT_DIR/.env.example" ]]; then
    cp "$ROOT_DIR/.env.example" "$ROOT_DIR/.env"
    echo "      Created .env from .env.example"
  else
    echo "      .env already exists (or .env.example missing)"
  fi

  echo "[2/4] Setting up Python virtual environment (.venv)..."
  if [[ ! -d "$VENV_DIR" ]]; then
    "$PYTHON_BIN" -m venv "$VENV_DIR"
  fi
  activate_venv
  PYTHON_BIN="$(get_python)"

  echo "[3/4] Installing backend Python dependencies..."
  "$PYTHON_BIN" -m pip install --upgrade pip
  "$PYTHON_BIN" -m pip install -r "$BACKEND_DIR/requirements.txt"

  echo "[4/4] Installing frontend npm dependencies..."
  npm --prefix "$FRONTEND_DIR" install

  echo "Setup complete! Run './verirag.sh start' to launch VeriRAG."
}

cmd_backend() {
  activate_venv
  PYTHON_BIN="$(get_python)"
  echo "Starting VeriRAG FastAPI backend on http://$BACKEND_HOST:$BACKEND_PORT ..."
  echo "Swagger docs: http://$BACKEND_HOST:$BACKEND_PORT/docs"
  cd "$BACKEND_DIR"
  exec "$PYTHON_BIN" -m uvicorn app.main:app --reload --host "$BACKEND_HOST" --port "$BACKEND_PORT"
}

cmd_frontend() {
  echo "Starting VeriRAG frontend on http://localhost:$FRONTEND_PORT ..."
  exec npm --prefix "$FRONTEND_DIR" run dev -- --port "$FRONTEND_PORT"
}

cmd_start() {
  activate_venv
  PYTHON_BIN="$(get_python)"

  cleanup() {
    echo ""
    echo "Stopping VeriRAG services..."
    if [[ -n "${BACKEND_PID:-}" ]]; then
      kill "$BACKEND_PID" 2>/dev/null || true
    fi
    if [[ -n "${FRONTEND_PID:-}" ]]; then
      kill "$FRONTEND_PID" 2>/dev/null || true
    fi
    wait 2>/dev/null || true
    echo "Stopped."
  }
  trap cleanup INT TERM EXIT

  echo "=========================================="
  echo "  VeriRAG — Starting Full Stack"
  echo "  Backend : http://$BACKEND_HOST:$BACKEND_PORT"
  echo "  Docs    : http://$BACKEND_HOST:$BACKEND_PORT/docs"
  echo "  Frontend: http://localhost:$FRONTEND_PORT"
  echo "  Press Ctrl+C to stop both services."
  echo "=========================================="

  (cd "$BACKEND_DIR" && "$PYTHON_BIN" -m uvicorn app.main:app --reload --host "$BACKEND_HOST" --port "$BACKEND_PORT") &
  BACKEND_PID=$!

  sleep 2
  npm --prefix "$FRONTEND_DIR" run dev -- --port "$FRONTEND_PORT" &
  FRONTEND_PID=$!

  wait "$BACKEND_PID" "$FRONTEND_PID"
}

cmd_test_backend() {
  activate_venv
  PYTHON_BIN="$(get_python)"
  echo "Running backend pytest suite..."
  "$PYTHON_BIN" -m pytest "$BACKEND_DIR/tests" -v
}

cmd_test_frontend() {
  echo "Running frontend Vitest suite..."
  npm --prefix "$FRONTEND_DIR" test
}

cmd_test() {
  cmd_test_backend
  cmd_test_frontend
}

cmd_build() {
  echo "Building frontend production bundle..."
  npm --prefix "$FRONTEND_DIR" run build
}

cmd_health() {
  echo "Checking backend health..."
  curl -sf "http://$BACKEND_HOST:$BACKEND_PORT/api/health" && echo ""
  echo "Checking model status..."
  curl -sf "http://$BACKEND_HOST:$BACKEND_PORT/api/model/status" && echo ""
}

cmd_import_model() {
  if [[ $# -lt 1 ]]; then
    echo "Error: missing checkpoint source path or Hugging Face repo ID." >&2
    echo "Usage: ./verirag.sh import-model <source> [--hf]" >&2
    exit 1
  fi
  local source_arg="$1"
  shift
  activate_venv
  PYTHON_BIN="$(get_python)"
  "$PYTHON_BIN" "$ROOT_DIR/scripts/import_model.py" --source "$source_arg" "$@"
}

cmd_docker_up() {
  echo "Building and starting VeriRAG via Docker Compose..."
  docker compose -f "$ROOT_DIR/docker-compose.yml" up --build
}

cmd_docker_down() {
  echo "Stopping VeriRAG Docker Compose stack..."
  docker compose -f "$ROOT_DIR/docker-compose.yml" down
}

# ------------------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------------------
COMMAND="${1:-help}"
shift || true

case "$COMMAND" in
  setup)         cmd_setup "$@" ;;
  start)         cmd_start "$@" ;;
  backend)       cmd_backend "$@" ;;
  frontend)      cmd_frontend "$@" ;;
  test)          cmd_test "$@" ;;
  test-backend)  cmd_test_backend "$@" ;;
  test-frontend) cmd_test_frontend "$@" ;;
  build)         cmd_build "$@" ;;
  health)        cmd_health "$@" ;;
  import-model)  cmd_import_model "$@" ;;
  docker-up)     cmd_docker_up "$@" ;;
  docker-down)   cmd_docker_down "$@" ;;
  help|-h|--help) cmd_help ;;
  *)
    echo "Unknown command: $COMMAND" >&2
    cmd_help
    exit 1
    ;;
esac
