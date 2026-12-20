FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Create non-root user for security
RUN adduser --disabled-password --gecos "" appuser

WORKDIR /app

# Install production dependencies first (leverages Docker layer caching)
COPY requirements-prod.txt .
RUN pip install --no-cache-dir -r requirements-prod.txt

# Copy only the files needed for inference
COPY src/ ./src/
COPY models/ ./models/

# Switch to non-root user
RUN chown -R appuser:appuser /app
USER appuser

EXPOSE 5000

CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT:-5000} --workers 2 src.predict:app"]

