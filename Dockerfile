FROM python:3.11-slim

WORKDIR /app

ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    APP_DATA_DIR=/tmp/sme_credit_calibrator_data

COPY src ./src
COPY tests ./tests
COPY configs ./configs
COPY fixtures ./fixtures
COPY docs ./docs
COPY README.md pyproject.toml requirements.txt ./

EXPOSE 8000

CMD ["python3", "-m", "sme_credit_calibrator.cli", "serve", "--host", "0.0.0.0", "--port", "8000"]
