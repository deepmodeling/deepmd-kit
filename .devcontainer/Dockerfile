FROM mcr.microsoft.com/devcontainers/cpp:1-ubuntu-24.04

COPY --from=ghcr.io/astral-sh/uv:0.12.3 /uv /uvx /usr/local/bin/
RUN apt-get update && apt-get install -y --no-install-recommends doxygen

ENV DEEPMD_DEV=/home/vscode/.local/share/deepmd
ENV VIRTUAL_ENV=${DEEPMD_DEV}/venv UV_TORCH_BACKEND=cpu
ENV PATH=${VIRTUAL_ENV}/bin:${PATH}
