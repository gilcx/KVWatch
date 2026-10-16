FROM python:3.12-slim

WORKDIR /app

RUN pip install --no-cache-dir nvidia-ml-py

COPY dashboard.py /app/dashboard.py

EXPOSE 6769


CMD ["python", "/app/dashboard.py"]