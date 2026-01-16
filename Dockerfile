# MedGemma Radiology Assistant

This Docker container runs the MedGemma-powered radiology assistant application.

## Prerequisites
- Docker with NVIDIA GPU support
- NVIDIA Container Toolkit installed
- GPU with at least 8GB VRAM (16GB+ recommended)

## Building

```bash
docker build -t medgemma-demo .
```

## Running

```bash
# With GPU support
docker run --gpus all -p 7860:7860 medgemma-demo

# Access at http://localhost:7860
```

## Environment Variables

- `HF_TOKEN`: Your Hugging Face token (required for model download)
- `GRADIO_SERVER_NAME`: Server name (default: 0.0.0.0)
- `GRADIO_SERVER_PORT`: Server port (default: 7860)

## Notes

- First run will download the model (~8GB)
- Model is cached in the container
- For production, mount a volume for model caching

---

FROM nvidia/cuda:12.1-runtime-ubuntu22.04

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3.11 \
    python3-pip \
    python3.11-venv \
    git \
    && rm -rf /var/lib/apt/lists/*

# Set Python 3.11 as default
RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1

# Create app directory
WORKDIR /app

# Copy requirements first for caching
COPY requirements.txt .

# Install Python dependencies
RUN pip3 install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Expose port
EXPOSE 7860

# Set default environment variables
ENV GRADIO_SERVER_NAME=0.0.0.0
ENV GRADIO_SERVER_PORT=7860

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:7860/ || exit 1

# Run the application
CMD ["python3", "app.py"]
