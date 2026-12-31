#!/usr/bin/env bash
set -euo pipefail
cd /home/site/wwwroot
exec python -m uvicorn backend.app.main:app --host 0.0.0.0 --port "${PORT:-8000}" --workers 1
