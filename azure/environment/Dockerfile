FROM python:3.12-slim

RUN pip install --no-cache-dir torch==2.12.1 --index-url https://download.pytorch.org/whl/cu126
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
