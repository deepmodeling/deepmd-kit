#!/bin/sh
# Package the C SDK and runtime plugins.

set -e

SCRIPT_PATH=$(dirname "$(realpath -s "$0")")
. "${SCRIPT_PATH}/build_parallel.sh"
if [ -z "${INSTALL_PREFIX}" ]; then
	INSTALL_PREFIX=$(realpath -s "${SCRIPT_PATH}/../../dp_c")
fi
mkdir -p "${INSTALL_PREFIX}"
echo "Installing DeePMD-kit to ${INSTALL_PREFIX}"

#------------------

BUILD_TMP_DIR=${SCRIPT_PATH}/../build_c
mkdir -p "${BUILD_TMP_DIR}"
cd "${BUILD_TMP_DIR}"
set --
if [ -n "${PYTHON_BIN:-}" ]; then
	set -- "-DPython_EXECUTABLE=${PYTHON_BIN}"
	if [ -z "${CUDA_NVRTC_LIBRARY:-}" ]; then
		CUDA_NVRTC_LIBRARY=$(
			"${PYTHON_BIN}" - <<'PYTHON'
import sys
from pathlib import Path

for root in sys.path:
    for library in sorted(Path(root).glob("nvidia/*/lib/libnvrtc.so*")):
        if library.is_file():
            print(library)
            raise SystemExit
PYTHON
		)
	fi
fi
if [ -n "${CUDA_NVRTC_LIBRARY:-}" ]; then
	set -- "$@" "-DCUDA_nvrtc_LIBRARY=${CUDA_NVRTC_LIBRARY}"
fi
cmake -DCMAKE_INSTALL_PREFIX="${INSTALL_PREFIX}" \
	-DUSE_CUDA_TOOLKIT="${USE_CUDA_TOOLKIT:-TRUE}" \
	-DPACKAGE_C=TRUE \
	-DENABLE_PYTORCH="${ENABLE_PYTORCH:-TRUE}" \
	-DUSE_PT_PYTHON_LIBS="${USE_PT_PYTHON_LIBS:-TRUE}" \
	-DPACKAGE_C_RUNTIME_DEPENDENCY_PRE_EXCLUDE_REGEXES="${PACKAGE_C_RUNTIME_DEPENDENCY_PRE_EXCLUDE_REGEXES:-}" \
	-DPACKAGE_C_RUNTIME_DEPENDENCY_POST_EXCLUDE_REGEXES="${PACKAGE_C_RUNTIME_DEPENDENCY_POST_EXCLUDE_REGEXES:-}" \
	"$@" ${CMAKE_EXTRA_ARGS:-} ..
cmake --build .
cmake --install .

#------------------

# fix runpath
for ii in "${BUILD_TMP_DIR}"/libdeepmd_c/lib/*.so*; do
	patchelf --set-rpath \$ORIGIN "$ii"
done

if [ ! -f "${BUILD_TMP_DIR}/libdeepmd_c/lib/libdeepmd_backend_ptexpt.so" ]; then
	unset PYTORCH_RUNTIME_DOWNLOAD_URL
elif [ -z "${PYTORCH_RUNTIME_DOWNLOAD_URL:-}" ] && [ -n "${PYTHON_BIN:-}" ]; then
	PYTORCH_RUNTIME_DOWNLOAD_URL=$(
		"${PYTHON_BIN}" - <<'PY'
from urllib.parse import quote

import torch

version = torch.__version__
if "+" in version:
    variant = version.split("+", 1)[1]
else:
    cuda_version = torch.version.cuda
    variant = "cu" + cuda_version.replace(".", "") if cuda_version else "cpu"
    version = f"{version}+{variant}"

if variant == "cpu" or variant.startswith("cu"):
    print(
        f"https://download.pytorch.org/libtorch/{variant}/"
        f"libtorch-shared-with-deps-{quote(version, safe='')}.zip"
    )
PY
	)
fi

if [ -n "${PYTORCH_RUNTIME_DOWNLOAD_URL:-}" ]; then
	cat >"${BUILD_TMP_DIR}/libdeepmd_c/README.md" <<EOF
To run a model with the C or C++ interface, install the libtorch runtime matching this package:

${PYTORCH_RUNTIME_DOWNLOAD_URL}

Run ./download_libtorch.sh from this directory to install libtorch.
Before running the client, use . ./libtorch_env.sh to add its libraries to LD_LIBRARY_PATH.
EOF
	cat >"${BUILD_TMP_DIR}/libdeepmd_c/download_libtorch.sh" <<'EOF'
#!/bin/sh

set -eu

LIBTORCH_DOWNLOAD_URL="__PYTORCH_RUNTIME_DOWNLOAD_URL__"
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
DEST_DIR=${1:-"${SCRIPT_DIR}"}
ARCHIVE_PATH=${LIBTORCH_ARCHIVE:-"${SCRIPT_DIR}/libtorch.zip"}

mkdir -p "${DEST_DIR}"

if [ -d "${DEST_DIR}/libtorch" ]; then
	echo "libtorch already exists at ${DEST_DIR}/libtorch"
else
	echo "Downloading ${LIBTORCH_DOWNLOAD_URL}"
	if command -v curl >/dev/null 2>&1; then
		curl -L --fail --retry 3 -o "${ARCHIVE_PATH}" "${LIBTORCH_DOWNLOAD_URL}"
	elif command -v wget >/dev/null 2>&1; then
		wget -O "${ARCHIVE_PATH}" "${LIBTORCH_DOWNLOAD_URL}"
	else
		echo "curl or wget is required to download libtorch." >&2
		exit 1
	fi

	echo "Extracting ${ARCHIVE_PATH} to ${DEST_DIR}"
	if command -v unzip >/dev/null 2>&1; then
		unzip -q -o "${ARCHIVE_PATH}" -d "${DEST_DIR}"
	elif command -v python3 >/dev/null 2>&1; then
		ZIP_ARCHIVE="${ARCHIVE_PATH}" ZIP_DEST_DIR="${DEST_DIR}" python3 - <<'PY'
import os
import zipfile

with zipfile.ZipFile(os.environ["ZIP_ARCHIVE"]) as zip_file:
    zip_file.extractall(os.environ["ZIP_DEST_DIR"])
PY
	elif command -v python >/dev/null 2>&1; then
		ZIP_ARCHIVE="${ARCHIVE_PATH}" ZIP_DEST_DIR="${DEST_DIR}" python - <<'PY'
import os
import zipfile

with zipfile.ZipFile(os.environ["ZIP_ARCHIVE"]) as zip_file:
    zip_file.extractall(os.environ["ZIP_DEST_DIR"])
PY
	else
		echo "unzip or python is required to extract libtorch." >&2
		exit 1
	fi
fi

cat >"${SCRIPT_DIR}/libtorch_env.sh" <<EOF_ENV
export LD_LIBRARY_PATH="${DEST_DIR}/libtorch/lib:\${LD_LIBRARY_PATH:-}"
EOF_ENV

echo "libtorch is available at ${DEST_DIR}/libtorch"
echo "Run this before starting the C or C++ client:"
echo "  . ${SCRIPT_DIR}/libtorch_env.sh"
EOF
	sed -i "s#__PYTORCH_RUNTIME_DOWNLOAD_URL__#${PYTORCH_RUNTIME_DOWNLOAD_URL}#g" "${BUILD_TMP_DIR}/libdeepmd_c/download_libtorch.sh"
	chmod +x "${BUILD_TMP_DIR}/libdeepmd_c/download_libtorch.sh"
elif [ -f "${BUILD_TMP_DIR}/libdeepmd_c/lib/libdeepmd_backend_ptexpt.so" ]; then
	echo "Cannot determine the libtorch download URL. Set PYTORCH_RUNTIME_DOWNLOAD_URL or PYTHON_BIN to include the runtime helper." >&2
fi

tar vczf "${SCRIPT_PATH}/../../libdeepmd_c.tar.gz" -C "${BUILD_TMP_DIR}" libdeepmd_c
