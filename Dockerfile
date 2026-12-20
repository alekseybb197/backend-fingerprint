FROM python:3.13-slim

RUN useradd --create-home --uid 10001 app
WORKDIR /app
# Только рабочие зависимости: requirements.txt — полный freeze окружения разработки (pytest, PyInstaller).
COPY requirements-runtime.txt .
RUN pip install --no-cache-dir -r requirements-runtime.txt
COPY backend_fingerprint ./backend_fingerprint

USER app
EXPOSE 8088
# В контейнере слушаем все интерфейсы; наружу публикуйте только за reverse proxy / в приватной сети.
ENTRYPOINT ["python", "-m", "backend_fingerprint"]
CMD ["serve", "--config", "/config/config.yaml", "--host", "0.0.0.0", "--port", "8088"]
