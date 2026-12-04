FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY worker.py worker_core.py ./
COPY engines engines
CMD ["python", "-u", "worker.py"]
