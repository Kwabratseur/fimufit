#!/usr/bin/env sh
# Start fimufit on macOS or Linux. The first start installs everything (a few minutes).
# macOS: double-click start_fimufit.command instead.
set -e
cd "$(dirname "$0")"

PY=$(command -v python3 || command -v python || true)
if [ -z "$PY" ]; then
  echo "Python 3 was not found. Install it from https://www.python.org/downloads/ (macOS) or your package manager (Linux)."
  exit 1
fi

if [ ! -x .venv/bin/python ]; then
  echo "Setting up fimufit for the first time..."
  "$PY" -m venv .venv
  .venv/bin/python -m pip install --upgrade pip >/dev/null
  .venv/bin/python -m pip install .
fi

exec .venv/bin/python -m mufit.ui "$@"
