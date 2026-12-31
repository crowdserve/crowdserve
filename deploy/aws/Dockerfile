FROM python:3.11-slim
RUN pip install --no-cache-dir fastapi==0.170.8 uvicorn==0.58.0 httpx==0.29.0
WORKDIR /app
COPY servellm/__init__.py servellm/
COPY servellm/router servellm/router
USER nobody
ENTRYPOINT ["python", "-m", "servellm.router"]
