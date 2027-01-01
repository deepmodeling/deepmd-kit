FROM python:3.13-slim
RUN --mount=type=bind,source=.,target=/offline \
    python -m pip install --no-index --no-cache-dir --only-binary=:all: \
        --find-links /offline/wheels --require-hashes -r /offline/requirements.txt && \
    python -m pip check && dp --version
WORKDIR /work
CMD ["dp", "--help"]
