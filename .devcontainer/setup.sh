#!/bin/bash
# Use the editable build for both the Python package and the native SDK.
set -euo pipefail

cd "$(dirname "$0")/.."
. tools/build/versions.env
. tools/build/build_parallel.sh

uv venv --python "$PYTHON_VERSION" --allow-existing .venv
export VIRTUAL_ENV="$PWD/.venv" UV_TORCH_BACKEND=cpu
export PATH="$VIRTUAL_ENV/bin:$PATH"
uv pip install --group dev --group pin_pytorch_cpu
PYTORCH_ROOT=$(python -c 'import torch; print(torch.__path__[0])')
export PYTORCH_ROOT DP_LAMMPS_VERSION="$LAMMPS_VERSION" DP_BUILD_TESTING=1
uv pip install -e '.[lmp,mpi,test]' --group docs --reinstall-package deepmd-kit \
	--group pin_pytorch_cpu \
	--config-settings-package "deepmd-kit:build-dir=$PWD/build/dev" \
	--config-settings-package deepmd-kit:cmake.build-type=Debug \
	--config-settings-package deepmd-kit:cmake.define.DEEPMD_INSTALL_SDK=ON \
	--config-settings-package deepmd-kit:install.components=python
cmake --install build/dev --component sdk --prefix "$PWD/build/install"
dp --version
