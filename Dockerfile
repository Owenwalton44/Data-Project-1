# Small official Python image
FROM python:3.12-slim

# Link the published image (ghcr.io) back to this GitHub repository
LABEL org.opencontainers.image.source="https://github.com/Owenwalton44/Data-Project-1"
LABEL org.opencontainers.image.description="Wine Quality ETL pipeline"
LABEL org.opencontainers.image.licenses="MIT"

# Everything lives in /app inside the container
WORKDIR /app

# Install dependencies first so Docker can cache this layer
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the pipeline code, sample data, and tests
COPY src/ src/
COPY data/ data/
COPY tests/ tests/
COPY pytest.ini .

# Default command: run the full pipeline (reads /app/data, writes /app/output)
CMD ["python", "src/etl.py", "--data-dir", "data", "--output-dir", "output"]
