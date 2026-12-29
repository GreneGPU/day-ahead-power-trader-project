# Build from the repository's root: docker build -f assistant/Dockerfile -t ask-the-morning-note .
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/app/src:/app
WORKDIR /app
COPY assistant/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/intraday_power_quant src/intraday_power_quant
COPY api api
COPY deployment_data deployment_data
COPY public/strategy-presets.json public/
COPY assistant assistant
RUN useradd --no-create-home ask
# Prepared now, so the app starts faster when it wakes up.
RUN python -m compileall -q $(python -c "import site; print(site.getsitepackages()[0])") src api assistant
USER ask
EXPOSE 8000
CMD ["uvicorn", "assistant.app:app", "--host", "0.0.0.0", "--port", "8000"]
