FROM python:3.12-slim
RUN pip install --no-cache-dir uv
WORKDIR /app

# packages first: Docker reuses this step until they change
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-cache --no-dev

# then the code and the model
COPY app.py ./
COPY model ./model

CMD ["uv", "run", "--no-sync", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
