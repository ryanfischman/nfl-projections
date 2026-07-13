#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
exec streamlit run src/app/Home.py --server.fileWatcherType none --server.port 8501
