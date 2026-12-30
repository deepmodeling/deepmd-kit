#!/bin/sh
# Validate the C package in a clean manylinux runtime.
set -e

SCRIPT_PATH=$(dirname "$(realpath -s "$0")")
MANYLINUX_IMAGE=${MANYLINUX_IMAGE:-quay.io/pypa/manylinux_2_28_x86_64:latest}

. "${SCRIPT_PATH}/build_parallel.sh"
docker run --rm -i -e CMAKE_BUILD_PARALLEL_LEVEL -v "${SCRIPT_PATH}/../..":/root/deepmd-kit -w /root/deepmd-kit \
	-e CHECK_PYTORCH_RUNTIME="${CHECK_PYTORCH_RUNTIME:-1}" \
	-e PYTHON_BIN="${PYTHON_BIN:-/opt/python/cp311-cp311/bin/python}" \
	-e PYTORCH_DEPENDENCY_GROUP="${PYTORCH_DEPENDENCY_GROUP:-pin_pytorch_cpu}" \
	-e PYTORCH_TORCH_BACKEND="${PYTORCH_TORCH_BACKEND:-cpu}" \
	"${MANYLINUX_IMAGE}" /bin/bash -ls <<'TEST'
set -euo pipefail
export PATH="$(dirname "${PYTHON_BIN}"):${PATH}"
work=$(mktemp -d)
tar xzf libdeepmd_c.tar.gz -C "${work}"
package=${work}/libdeepmd_c
if [ -f "${package}/download_libtorch.sh" ]; then
    sh -n "${package}/download_libtorch.sh"
fi

# A C client must link and load before Torch is installed.
gcc examples/infer_water/infer_water.c -std=c99 -L "${package}/lib" -I "${package}/include" \
    -ldeepmd_c -Wl,-rpath,"${package}/lib" -o "${work}/infer_water"
ldd "${work}/infer_water" | tee "${work}/client.ldd"
if grep -Eq 'not found|libtorch|libc10' "${work}/client.ldd"; then
    exit 1
fi

if [ "${CHECK_PYTORCH_RUNTIME}" = 0 ]; then
    exit 0
fi

# The Python exporter and the C client use the same packaged operators.
"${PYTHON_BIN}" -m pip install uv
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0="${PWD}"
DP_ENABLE_PYTORCH=0 source/install/uv_with_retry.sh pip install --python "${PYTHON_BIN}" \
    --group "${PYTORCH_DEPENDENCY_GROUP}" --torch-backend "${PYTORCH_TORCH_BACKEND}" '.[torch]'
model="${PWD}/source/tests/infer/deeppot_sea.yaml"
cd "${work}"
torch_dirs=$("${PYTHON_BIN}" - <<'PY'
import sys
from pathlib import Path

import torch

dirs = [Path(torch.__file__).resolve().parent / "lib"]
for root in sys.path:
    dirs.extend(sorted(Path(root).glob("nvidia/*/lib")))
print(":".join(str(path) for path in dict.fromkeys(dirs)))
PY
)
export LD_LIBRARY_PATH="${package}/lib:${torch_dirs}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
ldd "${package}/lib/libdeepmd_backend_ptexpt.so" "${package}/lib/libdeepmd_op_pt.so" | tee runtime.ldd
if grep -q "not found" runtime.ldd; then
    exit 1
fi
"${PYTHON_BIN}" - "${model}" <<'PY'
import sys
from pathlib import Path

import torch

torch.ops.load_library(Path("libdeepmd_c/lib/libdeepmd_op_pt.so").resolve())

from deepmd.dpmodel.serialization import load_dp_model
from deepmd.pt_expt.export.serialization import deserialize_to_file

deserialize_to_file("model.pt2", load_dp_model(sys.argv[1]), do_atomic_virial=True)
PY
./infer_water model.pt2
TEST
