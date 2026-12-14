FROM python:3.11-slim
WORKDIR /app
COPY configuration/ configuration/
RUN python -m pip install --no-cache-dir -r configuration/requirements.txt
COPY . .
EXPOSE 8501
CMD ["python","-m","streamlit","run","frontend/app.py","--server.address=0.0.0.0","--server.headless=true"]
