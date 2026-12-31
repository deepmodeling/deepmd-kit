#!/bin/bash
# Use the editable build for both the Python package and the native SDK.
set -euo pipefail

cd "$(dirname "$0")/.."
: "${DEEPMD_DEV:?Run setup in the DeePMD development container}"
. tools/build/versions.env
. tools/build/build_parallel.sh

uv venv --python "$PYTHON_VERSION" --allow-existing "$VIRTUAL_ENV"
uv pip install --group dev --group pin_pytorch
PYTORCH_ROOT=$(python -c 'import torch; print(torch.__path__[0])')
export PYTORCH_ROOT DP_LAMMPS_VERSION="$LAMMPS_WHEEL_VERSION" DP_BUILD_TESTING=1
uv pip install -e '.[lmp,mpi,test]' --group docs --reinstall-package deepmd-kit \
	--group pin_pytorch \
	--config-settings-package "deepmd-kit:build-dir=$DEEPMD_DEV/build" \
	--config-settings-package "deepmd-kit:cmake.define.Python_EXECUTABLE=$VIRTUAL_ENV/bin/python" \
	--config-settings-package deepmd-kit:cmake.build-type=Debug \
	--config-settings-package deepmd-kit:cmake.define.DEEPMD_INSTALL_SDK=ON
cmake --install "$DEEPMD_DEV/build" --component sdk --prefix "$DEEPMD_DEV/sdk"
dp --version
