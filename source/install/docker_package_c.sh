#!/bin/sh
set -e

SCRIPT_PATH=$(dirname "$(realpath -s "$0")")
MANYLINUX_CUDA_IMAGE=${MANYLINUX_CUDA_IMAGE:-quay.io/manylinux_cuda/manylinux_2_28_x86_64_cuda12_9:latest}

. "${SCRIPT_PATH}/build_parallel.sh"
docker run --rm -i -e CMAKE_BUILD_PARALLEL_LEVEL -v "${SCRIPT_PATH}/../..":/root/deepmd-kit -w /root/deepmd-kit \
	-e CIBUILDWHEEL="${CIBUILDWHEEL:-1}" \
	-e ENABLE_PYTORCH="${ENABLE_PYTORCH:-TRUE}" \
	-e PACKAGE_C_RUNTIME_DEPENDENCY_PRE_EXCLUDE_REGEXES="${PACKAGE_C_RUNTIME_DEPENDENCY_PRE_EXCLUDE_REGEXES:-}" \
	-e PACKAGE_C_RUNTIME_DEPENDENCY_POST_EXCLUDE_REGEXES="${PACKAGE_C_RUNTIME_DEPENDENCY_POST_EXCLUDE_REGEXES:-}" \
	-e PYTORCH_DEPENDENCY_GROUP="${PYTORCH_DEPENDENCY_GROUP:-pin_pytorch_cpu}" \
	-e PYTHON_BIN="${PYTHON_BIN:-/opt/python/cp311-cp311/bin/python}" \
	-e PYTORCH_RUNTIME_DOWNLOAD_URL="${PYTORCH_RUNTIME_DOWNLOAD_URL:-}" \
	-e PYTORCH_TORCH_BACKEND="${PYTORCH_TORCH_BACKEND:-cpu}" \
	-e USE_CUDA_TOOLKIT="${USE_CUDA_TOOLKIT:-TRUE}" \
	"${MANYLINUX_CUDA_IMAGE}" /bin/bash -ls <<'BUILD'
set -euo pipefail
export PATH="$(dirname "${PYTHON_BIN}"):${PATH}"
packages=(cmake ninja patchelf)
case "${ENABLE_PYTORCH^^}" in
    TRUE | ON | YES | 1) packages+=(--group "${PYTORCH_DEPENDENCY_GROUP}" --torch-backend "${PYTORCH_TORCH_BACKEND}") ;;
    FALSE | OFF | NO | 0) ;;
    *)
        echo "ENABLE_PYTORCH must be TRUE or FALSE, got '${ENABLE_PYTORCH}'." >&2
        exit 2
        ;;
esac
"${PYTHON_BIN}" -m pip install uv
source/install/uv_with_retry.sh pip install --python "${PYTHON_BIN}" "${packages[@]}"
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0="${PWD}"
/bin/sh source/install/package_c.sh
BUILD
