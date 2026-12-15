FROM python:3.13-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY gateway.py .

# Avoid fetching the remote pricing map for this entirely local deployment.
ENV LITELLM_LOCAL_MODEL_COST_MAP=True
ENV DO_NOT_TRACK=True
ENV PYTHONUNBUFFERED=1
EXPOSE 4000

# The round-robin counter is process-local: retain exactly one worker.
CMD ["uvicorn", "gateway:create_app", "--factory", "--host", "0.0.0.0", "--port", "4000", "--workers", "1"]
