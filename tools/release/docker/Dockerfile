ARG PYTHON_VERSION
ARG UV_VERSION
FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv
FROM python:${PYTHON_VERSION} AS install
ARG CUDA_VERSION
COPY --from=uv /uv /bin/uv
ENV VIRTUAL_ENV=/opt/deepmd-kit
ENV PATH="${VIRTUAL_ENV}/bin:${PATH}"
COPY dist /dist
RUN set -eu; \
    set -- /dist/deepmd_kit-*manylinux*_x86_64.whl; \
    test "$#" -eq 1; test -f "$1"; \
    uv venv --python /usr/local/bin/python "$VIRTUAL_ENV"; \
    uv pip install --torch-backend="cu$(echo "$CUDA_VERSION" | tr -d .)" \
        "$1[cu${CUDA_VERSION%%.*},lmp,ipi]"

FROM python:${PYTHON_VERSION}
COPY --from=install /opt/deepmd-kit /opt/deepmd-kit
ENV PATH="/opt/deepmd-kit/bin:${PATH}"
RUN dp -h && python -m deepmd -h && dp_ipi \
    && plugins=$(echo 'plugin list' | lmp -log none) \
    && echo "$plugins" | grep -F 'pair style plugin deepmd'
CMD ["/bin/bash"]
