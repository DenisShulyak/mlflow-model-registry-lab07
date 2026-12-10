FROM python:3.13-slim AS registry
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# MLflow 3.8 imports a pool class removed in SQLAlchemy 2.1.
RUN pip install --no-cache-dir SQLAlchemy==2.0.46
COPY main.py .
EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
