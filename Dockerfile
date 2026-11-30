FROM node:24-bookworm-slim AS frontend
WORKDIR /web
COPY webapp/package*.json ./
RUN npm ci
COPY webapp/ ./
RUN npm run build

FROM python:3.13-slim-bookworm
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONUTF8=1
RUN apt-get update && apt-get install -y --no-install-recommends fonts-noto-cjk
COPY requirements*.txt ./
RUN pip install --no-cache-dir -r requirements-container.txt
COPY psyagent/ ./psyagent/
COPY scripts/ ./scripts/
COPY evals/ ./evals/
COPY data/evidence/ ./data/evidence/
COPY data/eval/ ./data/eval/
COPY --from=frontend /web/dist ./webapp/dist
EXPOSE 8770
CMD ["python", "scripts/54_serve_platform.py", "--host", "0.0.0.0", "--port", "8770"]
