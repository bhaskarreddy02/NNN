FROM python:3.12-slim

WORKDIR /app

# System libraries required by OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt gunicorn

COPY config.yaml .
COPY src/ ./src/
COPY models/ ./models/
COPY yolov8n.pt .

RUN mkdir -p outputs/uploads data/raw_videos/standing data/raw_videos/walking \
    data/frames/standing data/frames/walking data/splits/train/standing \
    data/splits/train/walking data/splits/val/standing data/splits/val/walking \
    data/test_videos/standing data/test_videos/walking

ENV PORT=7860
EXPOSE 7860

CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT} --timeout 300 --workers 1 --chdir src web_app:app"]
