# Multi-platform base image for Flipkart Review API
FROM python:3.12-slim

# Prevent Python from writing .pyc files and enable unbuffered output
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=5000 \
    HOST=0.0.0.0 \
    SCRAPER_TIMEOUT_SHORT=60 \
    SCRAPER_TIMEOUT_LONG=900 \
    MAX_CONCURRENT_SCRAPES=2 \
    NLTK_DATA=/usr/local/share/nltk_data

WORKDIR /app

# Install system dependencies required for network/certificates and healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create non-root runtime user and grant ownership of /app
RUN groupadd --system appuser && \
    useradd --system --gid appuser --create-home --home-dir /home/appuser appuser && \
    chown -R appuser:appuser /app /home/appuser

# Copy and install Python dependencies (utilizing layer cache) and pre-download VADER lexicon
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt && \
    mkdir -p "${NLTK_DATA}" && \
    python -c "import nltk, zipfile, pathlib; d=pathlib.Path('/usr/local/share/nltk_data'); nltk.download('vader_lexicon', download_dir=str(d), quiet=False); z=d/'sentiment'/'vader_lexicon.zip'; zipfile.ZipFile(z).extractall(d/'sentiment') if z.exists() else None" && \
    chmod -R a+rX "${NLTK_DATA}"

# Copy application files owned by non-root user and ensure /app directory remains writable
COPY --chown=appuser:appuser . .
RUN chown -R appuser:appuser /app /home/appuser

# Run container as non-root user
USER appuser

# Verify VADER lexicon loads cleanly as non-root user at build time
RUN python -c "from nltk.sentiment.vader import SentimentIntensityAnalyzer; SentimentIntensityAnalyzer()"

# Expose default API port
EXPOSE 5000

# Healthcheck (respects dynamic PORT env var over IPv4 loopback)
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${PORT:-5000}/health" || exit 1

# Start production server as PID 1 (respects HOST, PORT, WEB_CONCURRENCY, and SCRAPER_TIMEOUT_LONG + 30 = 930)
CMD ["sh", "-c", "case \"${SCRAPER_TIMEOUT_LONG}\" in ''|*[!0-9]*) T=930 ;; *) T=$(( SCRAPER_TIMEOUT_LONG + 30 )) ;; esac; exec gunicorn -b \"${HOST:-0.0.0.0}:${PORT:-5000}\" --workers \"${WEB_CONCURRENCY:-2}\" --worker-class gthread --threads 4 --timeout \"${T}\" app:app"]
