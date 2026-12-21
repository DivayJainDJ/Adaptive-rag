FROM python:3.13-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src src
COPY demo/data demo/data
RUN mkdir -p /data /cache && chown -R 10001:10001 /data /cache
USER 10001:10001
