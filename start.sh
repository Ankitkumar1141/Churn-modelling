#!/bin/bash
set -e

# 1. Start FastAPI backend on internal port 8000
echo "==> Starting FastAPI backend on port 8000..."
uvicorn app:app --host 0.0.0.0 --port 8000 &
FASTAPI_PID=$!

# 2. Start Streamlit frontend on Render's public $PORT (or 8501 if local)
RENDER_PORT="${PORT:-8501}"
echo "==> Starting Streamlit frontend on public port $RENDER_PORT..."
streamlit run frontend/streamlit_app.py \
    --server.port="$RENDER_PORT" \
    --server.address=0.0.0.0 \
    --server.enableCORS=false \
    --server.enableXsrfProtection=false \
    --server.headless=true &
STREAMLIT_PID=$!

# Wait for either process to exit
wait -n $FASTAPI_PID $STREAMLIT_PID
exit $?
