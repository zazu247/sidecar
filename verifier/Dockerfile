# Verifier image: stock Python plus numpy, which the frozen manipulation
# estimator (emomas/character/manipulation.py, mounted read-only) needs.
# The verifier code itself is mounted read-only by compose; nothing is copied.
FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
RUN pip install "numpy>=1.26,<3"
WORKDIR /app
