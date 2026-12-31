FROM python:3.11-slim
RUN pip install --no-cache-dir fastapi==0.170.8 uvicorn==0.58.0 httpx==0.29.0
WORKDIR /app
COPY crowdserve/__init__.py crowdserve/
COPY crowdserve/router crowdserve/router
USER nobody
ENTRYPOINT ["python", "-m", "crowdserve.router"]
