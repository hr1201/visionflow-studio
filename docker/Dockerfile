FROM node:22-bookworm-slim AS frontend
WORKDIR /build/web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.12-slim
ENV VF_DATA_DIR=/data VF_WEB_DIST_DIR=/app/web/dist \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg fonts-noto-cjk \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app/backend
COPY backend/ ./
RUN pip install --no-cache-dir .
WORKDIR /app
COPY --from=frontend /build/web/dist/ /app/web/dist/
VOLUME ["/data"]
EXPOSE 8000
CMD ["visionflow", "serve", "--host", "0.0.0.0", "--port", "8000"]
