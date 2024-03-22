FROM python:3.13-slim

# System deps for compiled packages (xgboost needs OpenMP)
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first (layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy only runtime files (matching original scope + new packages)
COPY config.py db.py ensemble.py labels.py live_bot.py monitoring.py utils.py log_setup.py risk.py metrics.py ./
COPY data/ ./data/
COPY features/ ./features/
COPY live/ ./live/

# Logs and cache created at runtime via volumes
RUN mkdir -p /app/logs /app/cache

CMD ["python", "-u", "live_bot.py"]