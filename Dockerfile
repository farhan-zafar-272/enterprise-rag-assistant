FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# CPU-only torch is much smaller than the default GPU build.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch

# Dependencies first: this layer is reused when only code changes.
COPY requirements.txt .
RUN pip install -r requirements.txt

# Then the project itself.
COPY pyproject.toml ./
COPY src ./src
RUN pip install .

EXPOSE 8000

CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]