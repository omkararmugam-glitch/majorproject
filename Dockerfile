# One image for both services: the FastAPI backend (default command) and the Streamlit app
# (compose overrides the command). Code only: models, artifacts and data are mounted as volumes
# (seeded from the runtime bundle, see docs/DEPLOYMENT.md) and are never built, fitted or copied here.

# ---- build stage: resolve the pinned lock into a venv -------------------------------------------
FROM python:3.12.10-slim AS build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
COPY requirements.lock /tmp/requirements.lock
# The lock already points pip at the CPU-only torch index (--extra-index-url ...whl/cpu).
# colorama is a Windows-only marker the lock evaluated on the reference machine; harmless here.
# xgboost's Linux wheel pulls nvidia-nccl (205 MB, multi-GPU only); CPU inference never loads it.
RUN pip install --require-virtualenv -r /tmp/requirements.lock \
 && pip uninstall -y nvidia-nccl-cu13 \
 && find /opt/venv -name '__pycache__' -prune -exec rm -rf {} + \
 && find /opt/venv -name 'tests' -path '*/site-packages/*/tests' -prune -exec rm -rf {} +

# ---- runtime stage ------------------------------------------------------------------------------
FROM python:3.12.10-slim
ARG GIT_COMMIT=unknown
ARG BUILD_DATE=unknown
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/data/cache/hf \
    SOLAR_ACTIVITY_DB=/data/db/activity.db \
    GRIDMIND_AUDIT_DB_URL=sqlite:////data/db/rag_audit.db \
    SOLAR_GIT_COMMIT=${GIT_COMMIT}
RUN groupadd --system --gid 10001 solar \
 && useradd --system --uid 10001 --gid solar --home-dir /app --shell /usr/sbin/nologin solar \
 && mkdir -p /app/artifacts/sites /app/artifacts/live_sites /app/data /data/db /data/cache \
 && chown -R solar:solar /app /data
COPY --from=build /opt/venv /opt/venv
WORKDIR /app
COPY --chown=solar:solar pyproject.toml ./
COPY --chown=solar:solar .streamlit ./.streamlit
COPY --chown=solar:solar configs ./configs
COPY --chown=solar:solar results ./results
COPY --chown=solar:solar src ./src
COPY --chown=solar:solar gridmind_rag ./gridmind_rag
COPY --chown=solar:solar reports ./reports
COPY --chown=solar:solar api ./api
COPY --chown=solar:solar app ./app
# Versions are read from the installed venv, so the record cannot drift from what actually runs.
RUN python -c "import json; from api.ops import build_info; from api.settings import ApiSettings; \
d = build_info(ApiSettings(build_info_file='/nonexistent')); d.pop('source'); d['build_date'] = '${BUILD_DATE}'; \
json.dump(d, open('BUILD_INFO.json', 'w'), indent=1)" \
 && cat BUILD_INFO.json
LABEL org.opencontainers.image.title="solar-prediction" \
      org.opencontainers.image.revision="${GIT_COMMIT}" \
      org.opencontainers.image.created="${BUILD_DATE}" \
      solar.python="3.12.10" \
      solar.torch="2.6.0+cpu" solar.fastapi="0.120.4" solar.streamlit="1.65.0" solar.pydantic="2.14.4"
USER solar
EXPOSE 8000 8501
# slim has no curl; the API container answers /health, the app container overrides this check.
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request,sys; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)" || exit 1
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
