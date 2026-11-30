# Run with: docker run -p 127.0.0.1:8000:8000 -v pe-data:/app/data publisher-evaluation
# CPU image: TF-IDF and ModernBERT score new articles; Qwen and Mistral show the released predictions only.
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.9.5 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy HF_HOME=/app/data/hf
COPY pyproject.toml uv.lock* README.md LICENSE ./
COPY src ./src
RUN uv sync --no-dev --extra cpu
COPY dataset ./dataset
COPY models ./models
RUN useradd -m app && mkdir -p data && chown -R app /app
USER app
EXPOSE 8000
CMD ["sh", "-c", "uv run --no-sync publisher-evaluation setup && uv run --no-sync publisher-evaluation serve --host 0.0.0.0 --port 8000 --allow-remote"]
