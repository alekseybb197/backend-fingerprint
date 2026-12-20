FROM python:3.13-slim

RUN useradd --create-home --uid 10001 app
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY llmverify ./llmverify

USER app
EXPOSE 8088
# В контейнере слушаем все интерфейсы; наружу публикуйте только за reverse proxy / в приватной сети.
ENTRYPOINT ["python", "-m", "llmverify"]
CMD ["serve", "--config", "/config/config.yaml", "--host", "0.0.0.0", "--port", "8088"]
