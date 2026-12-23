FROM python:3.11-slim

WORKDIR /workspace
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

COPY app/demo/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

COPY app ./app

EXPOSE 8000
CMD ["uvicorn", "app.demo.main:app", "--host", "0.0.0.0", "--port", "8000"]
