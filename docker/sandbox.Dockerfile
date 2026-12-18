FROM python:3.11-slim

RUN useradd --create-home --uid 10001 sandbox
RUN pip install --no-cache-dir \
    numpy==2.4.6 \
    pandas==2.3.3 \
    pyarrow==26.0.1 \
    duckdb==1.4.4 \
    matplotlib==3.10.8

ENV MPLCONFIGDIR=/tmp
USER 10001:10001
WORKDIR /work
