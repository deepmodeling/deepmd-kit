#!/bin/bash
# Install the Python package and SDK from a single CPU build.
set -euo pipefail

cd "$(dirname "$0")/.."
: "${DEEPMD_DEV:?Run setup in the DeePMD development container}"
. tools/build/build_parallel.sh

uv venv --python 3.13 --allow-existing "$VIRTUAL_ENV"
uv pip install --group dev --group docs --group mpi mpich 'torch==2.13.0+cpu'
uv pip install -e '.[test,ase,tensorboard]' --reinstall-package deepmd-kit \
	--no-build-isolation-package deepmd-kit \
	--config-settings-package deepmd-kit:deepmd.native=cpu \
	--config-settings-package "deepmd-kit:build-dir=$DEEPMD_DEV/build" \
	--config-settings-package deepmd-kit:cmake.build-type=Debug
build_id=$(python -c 'import json, importlib.metadata as m; print(json.loads(m.distribution("deepmd-kit").locate_file("deepmd/lib/native.json").read_bytes())["build_id"])')
sdk="$DEEPMD_DEV/sdk/$build_id"
cmake --install "$DEEPMD_DEV/build" --component sdk --prefix "$sdk"
printf 'SDK prefix: %s\n' "$sdk"
dp --version
