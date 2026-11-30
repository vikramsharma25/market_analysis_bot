#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."

if ! PYTHONPATH=./libs python3 -c "import ccxt, pandas, numpy, rich, questionary, smartmoneyconcepts, requests, scipy" 2>/dev/null; then
  echo "Installing Hunt dependencies into system Python..."
  python3 -m pip install -r requirements.txt || python3 -m pip install --break-system-packages -r requirements.txt
fi

exec python3 main.py --web
