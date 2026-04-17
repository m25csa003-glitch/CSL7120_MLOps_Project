# FROM nvidia/cuda:11.8.0-runtime-ubuntu22.04

# RUN apt-get update && apt-get install -y python3 python3-pip && rm -rf /var/lib/apt/lists/*

# WORKDIR /app

# COPY requirements.txt .
# RUN pip3 install --no-cache-dir -r requirements.txt

# COPY . .

# # Default command (overridden in docker-compose)
# CMD ["python3", "-m", "uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]

# ////////////////////Macbook Air M4//////////////////

FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8080"]


