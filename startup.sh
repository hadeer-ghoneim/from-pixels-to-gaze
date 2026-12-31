#!/usr/bin/env bash
set -euo pipefail
# Oryx runs the app from a temporary folder, not /home/site/wwwroot.
cd "$(dirname "$(readlink -f "$0")")"
exec python -m uvicorn backend.app.main:app --host 0.0.0.0 --port "${PORT:-8000}" --workers 1
