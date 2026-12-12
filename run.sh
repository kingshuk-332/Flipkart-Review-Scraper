#!/usr/bin/env bash
# Flipkart Review API - macOS / Linux Launcher
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$SCRIPT_DIR"

# Prefer project virtualenv if already bootstrapped, otherwise locate Python 3.9+
if [[ -x "$SCRIPT_DIR/.venv/bin/python" ]] && "$SCRIPT_DIR/.venv/bin/python" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 9) else 1)" &>/dev/null; then
    PYTHON_CMD="$SCRIPT_DIR/.venv/bin/python"
elif command -v python3 &>/dev/null && python3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 9) else 1)" &>/dev/null; then
    PYTHON_CMD="python3"
elif command -v python &>/dev/null && python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 9) else 1)" &>/dev/null; then
    PYTHON_CMD="python"
else
    echo "[-] Error: Python 3.9+ is not installed or not in PATH." >&2
    echo "    Please install Python 3.9+ from https://www.python.org/" >&2
    exit 1
fi

# Replace shell with the cross-platform bootstrap script for direct signal delivery
exec "$PYTHON_CMD" "$SCRIPT_DIR/run.py" "$@"
