FROM python:3.13-slim

WORKDIR /service
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt

ARG MODEL_VERSION=1.1.0
ENV MODEL_VERSION=${MODEL_VERSION}
COPY app/ app/
COPY artifacts/${MODEL_VERSION}/ artifacts/${MODEL_VERSION}/
USER 65534:65534

EXPOSE 8077
HEALTHCHECK --interval=15s --timeout=3s --retries=3 \
    CMD python -c "from urllib.request import urlopen; urlopen('http://127.0.0.1:8077/health', timeout=2).close()"
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8077"]
