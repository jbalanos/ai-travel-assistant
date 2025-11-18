FROM python:3.12-slim

WORKDIR /app

# Install uv
RUN pip install --no-cache-dir uv

# Copy project files
COPY pyproject.toml .
COPY src/ ./src/

# Install dependencies
RUN uv sync --frozen

# Expose port for FastAPI
EXPOSE 8000

# Run the application
CMD ["uv", "run", "uvicorn", "ai_travel_assistant.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
