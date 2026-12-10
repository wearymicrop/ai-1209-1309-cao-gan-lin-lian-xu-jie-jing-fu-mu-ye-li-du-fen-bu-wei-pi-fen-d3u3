FROM python:3.11-slim

ENV PYTHONPATH=/opt/glycryst/src \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /opt/glycryst

COPY pyproject.toml requirements.txt README.md ./
COPY src ./src
COPY data ./data
COPY tests ./tests
COPY docs ./docs

EXPOSE 8000

CMD ["python3", "-m", "glycryst_align.cli", "serve", "--host", "0.0.0.0", "--port", "8000"]
