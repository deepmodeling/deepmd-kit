FROM mcr.microsoft.com/devcontainers/cpp:1-ubuntu-24.04

COPY tools/build/versions.env /tmp/versions.env
RUN . /tmp/versions.env \
    && apt-get update \
    && apt-get install -y --no-install-recommends python3-venv \
    && python3 -m venv /opt/uv \
    && /opt/uv/bin/pip install --no-cache-dir "uv==$UV_VERSION" \
    && ln -s /opt/uv/bin/uv /usr/local/bin/uv \
    && ln -s /opt/uv/bin/uvx /usr/local/bin/uvx
