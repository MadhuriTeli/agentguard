FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY pyproject.toml README.md ./
COPY agentguard ./agentguard
COPY evals ./evals
# A regular (non-editable) install bundles the sample agents and eval suites in the wheel.
RUN pip install . \
 && useradd --create-home agentguard \
 && mkdir -p /data && chown agentguard /data

USER agentguard
ENV AGENTGUARD_DB=/data/agentguard.db
VOLUME /data
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
  CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/api/health', timeout=3)"
CMD ["agentguard", "serve", "--host", "0.0.0.0", "--port", "8000"]
