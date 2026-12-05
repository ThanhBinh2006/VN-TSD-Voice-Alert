FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DEBIAN_FRONTEND=noninteractive \
    XDG_CACHE_HOME=/app/outputs/.cache \
    YOLO_CONFIG_DIR=/app/outputs/.cache/ultralytics \
    MPLCONFIGDIR=/app/outputs/.cache/matplotlib \
    TORCH_HOME=/app/outputs/.cache/torch

WORKDIR /app

# Cài các gói hệ thống tối thiểu: ffmpeg (ghép âm thanh), espeak-ng (pyttsx3 offline), font Unicode tiếng Việt và curl (healthcheck)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    espeak-ng \
    ffmpeg \
    fonts-dejavu-core \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml ./

# Cài PyTorch CPU wheel nhẹ trước để tránh tải nhầm bộ CUDA nặng trên môi trường CPU
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1 torchvision==0.24.1 && \
    pip install -r requirements.txt

COPY app ./app
COPY configs ./configs
COPY models/context ./models/context
COPY tools ./tools
COPY ts_alert ./ts_alert

# Tạo sẵn thư mục gắn volume và chạy dưới quyền người dùng không phải root
RUN mkdir -p /app/models/yolo /app/outputs && \
    useradd --create-home --shell /bin/bash appuser && \
    chown -R appuser:appuser /app

USER appuser

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://127.0.0.1:5000/api/health || exit 1

CMD ["python", "-m", "app.main", "--host", "0.0.0.0", "--port", "5000", "--store", "sqlite"]
