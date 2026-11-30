# Single image running FastAPI (:8000) and Streamlit (:8501)
FROM python:3.11-slim

# libgomp1 is required by LightGBM / XGBoost at runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_DIR=/app/models \
    API_URL=http://localhost:8000 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

# dependencies first (cached layer)
COPY requirements-serving.txt .
RUN pip install --no-cache-dir -r requirements-serving.txt

# app code + trained artifacts
COPY app.py .
COPY api/ api/
COPY frontend/ frontend/
COPY models/ models/
COPY start.sh .
RUN chmod +x start.sh

# run as non-root
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen(\"http://localhost:8000/health\").status==200 else 1)"

CMD ["./start.sh"]