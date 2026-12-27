set -e

if [ -n "${LAMMPS_SOURCE_ROOT:-}" ]; then
	set -- -ULAMMPS_VERSION "-DLAMMPS_SOURCE_ROOT=${LAMMPS_SOURCE_ROOT}"
else
	set -- -ULAMMPS_SOURCE_ROOT -DLAMMPS_VERSION=stable_22Jul2025_update2
fi
#------------------

SCRIPT_PATH=$(dirname "$(realpath -s "$0")")
. "${SCRIPT_PATH}/build_native.sh"
if [ -z "$INSTALL_PREFIX" ]; then
	INSTALL_PREFIX=$(realpath -s "${SCRIPT_PATH}/../../dp")
fi
mkdir -p "${INSTALL_PREFIX}"
echo "Installing DeePMD-kit to ${INSTALL_PREFIX}"

#------------------

BUILD_TMP_DIR=${SCRIPT_PATH}/../build
mkdir -p "${BUILD_TMP_DIR}"
cd "${BUILD_TMP_DIR}"
build_native_sdk -DENABLE_TENSORFLOW=ON \
	-DENABLE_PYTORCH=ON \
	-DUSE_TF_PYTHON_LIBS=TRUE \
	-DUSE_PT_PYTHON_LIBS=TRUE \
	"$@" \
	${CMAKE_ARGS:-}

#------------------
echo "Congratulations! DeePMD-kit has been installed at ${INSTALL_PREFIX}"
