# Образ backend (Этап 0): лёгкий python:3.12-slim.
FROM python:3.12-slim

# Не писать .pyc, не буферизировать stdout/stderr.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# curl нужен для healthcheck-проверок и отладки (минимальный набор).
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# Сначала зависимости — для кэширования слоёв.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Затем исходный код приложения.
COPY . .

EXPOSE 8000

# Запуск ASGI-сервера.
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
