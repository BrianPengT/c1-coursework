# Backend Dockerfile for 5D Interpolator
FROM python:3.12-slim

# Set working directory
WORKDIR /app

# Copy backend files
COPY pyproject.toml .
COPY fivedreg ./fivedreg
COPY main.py .

# Install curl for healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*

# Install dependencies
RUN pip install --no-cache-dir setuptools wheel && \
    pip install --no-cache-dir -e .

# Expose port and run the application
EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]