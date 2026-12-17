FROM python:3.12.8-slim-bookworm
COPY ceemd/requirements.txt /tmp/requirements.txt
RUN python -m pip install --no-cache-dir -r /tmp/requirements.txt
WORKDIR /workspace
