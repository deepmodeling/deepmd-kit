FROM python:3.11 AS compile-image
ARG CUDA_VERSION="12.8"
RUN python -m pip install uv
RUN python -m uv venv /opt/deepmd-kit
# Make sure we use the virtualenv
ENV PATH="/opt/deepmd-kit/bin:$PATH"
ENV VIRTUAL_ENV="/opt/deepmd-kit"
# Install package
COPY dist /dist
RUN uv pip install --torch-backend="cu$(echo "$CUDA_VERSION" | tr -d .)" \
        "$(ls /dist/deepmd_kit-*manylinux*_x86_64.whl)[torch,cu${CUDA_VERSION%%.*},lmp,ipi]" \
    && dp -h \
    && lmp -h \
    && dp_ipi \
    && python -m deepmd -h

FROM python:3.11 AS build-image
COPY --from=compile-image /opt/deepmd-kit /opt/deepmd-kit
ENV PATH="/opt/deepmd-kit/bin:$PATH"
CMD ["/bin/bash"]
