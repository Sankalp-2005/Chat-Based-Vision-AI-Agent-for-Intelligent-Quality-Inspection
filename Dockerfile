# Use the official Python 3.12 slim image
FROM python:3.12-slim

# Install system dependencies required for OpenCV and other vision libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install uv for fast dependency management
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Set the working directory
WORKDIR /app

# Copy dependency files
COPY pyproject.toml uv.lock ./

# Install dependencies (excluding dev dependencies) using uv
RUN uv sync --frozen --no-dev

# Copy the rest of the application files
COPY . .

# Expose the Streamlit default port
EXPOSE 8501

# Set the entrypoint to run the main application using the uv environment
CMD ["uv", "run", "main.py"]
