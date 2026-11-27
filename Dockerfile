FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    USE_FOLIUM=1

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app.py check_env.py ./
COPY .streamlit ./.streamlit
RUN mkdir -p data

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
