FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AIRTRAIN_HOME=/data/airtrain \
    AIRTRAIN_PROXY_HOST=0.0.0.0 \
    AIRTRAIN_PROXY_PORT=8787

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir .

EXPOSE 8787

VOLUME ["/data/airtrain"]

CMD ["airtrain", "serve", "--host", "0.0.0.0", "--port", "8787"]
