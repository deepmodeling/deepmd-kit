set -e

SCRIPT_PATH=$(dirname "$(realpath -s "$0")")
. "${SCRIPT_PATH}/build_native.sh"

#------------------

INSTALL_PREFIX=${SCRIPT_PATH}/../../dp_test
BUILD_TMP_DIR=${SCRIPT_PATH}/../build_tests
mkdir -p "${BUILD_TMP_DIR}"
cd "${BUILD_TMP_DIR}"
build_native_sdk -DINSTALL_TENSORFLOW=TRUE \
	-DTENSORFLOW_ROOT="${INSTALL_PREFIX}" \
	-DBUILD_TESTING:BOOL=TRUE -DLAMMPS_VERSION=stable_22Jul2025_update2
ctest --output-on-failure
