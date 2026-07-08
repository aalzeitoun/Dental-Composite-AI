FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml README_refactor.md ./
COPY src ./src
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -e ".[dev]"

COPY data ./data
COPY tests ./tests
COPY reports ./reports

CMD ["python", "-m", "pytest"]
