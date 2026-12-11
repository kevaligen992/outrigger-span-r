FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY config /app/config
COPY docs /app/docs
COPY src /app/src
COPY tests /app/tests

EXPOSE 8080

CMD ["python3", "-m", "outrigger_span_r", "serve", "--host", "0.0.0.0", "--port", "8080"]
