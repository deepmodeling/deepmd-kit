#!/bin/bash
# Build the C archive and validate it in separate manylinux containers.
set -euo pipefail

case ${1:-} in
build | test) ;;
*)
	echo "Usage: $0 build|test" >&2
	exit 2
	;;
esac

root=$(realpath "$(dirname "$0")/../..")
. "$root/tools/build/build_parallel.sh"
image=${MANYLINUX_IMAGE:-quay.io/pypa/manylinux_2_28_x86_64:latest}
if [[ $1 == build && -n ${MANYLINUX_CUDA_IMAGE:-} ]]; then
	image=$MANYLINUX_CUDA_IMAGE
fi

docker run --rm -i -v "$root:/project" -w /project \
	--env-file "$root/tools/build/versions.env" -e CMAKE_BUILD_PARALLEL_LEVEL \
	-e DP_ENABLE_PYTORCH="${DP_ENABLE_PYTORCH:-1}" \
	-e DP_VARIANT="${DP_VARIANT:-cuda}" \
	-e PACKAGE_C_RUNTIME_DEPENDENCY_PRE_EXCLUDE_REGEXES \
	-e PACKAGE_C_RUNTIME_DEPENDENCY_POST_EXCLUDE_REGEXES \
	-e PYTORCH_DEPENDENCY_GROUP="${PYTORCH_DEPENDENCY_GROUP:-pin_pytorch}" \
	-e PYTORCH_TORCH_BACKEND="${PYTORCH_TORCH_BACKEND:-cpu}" \
	-e PYTORCH_RUNTIME_DOWNLOAD_URL -e PYTHON_BIN \
	"$image" /bin/bash -ls -- "$1" <<'CONTAINER'
set -euo pipefail
abi=cp${PYTHON_VERSION/./}
export PYTHON_BIN=${PYTHON_BIN:-/opt/python/$abi-$abi/bin/python}
PATH="$(dirname "$PYTHON_BIN"):$PATH"
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0="$PWD"

install_packages() {
    "$PYTHON_BIN" -m pip install "uv==$UV_VERSION"
    tools/ci/uv_with_retry.sh pip install --python "$PYTHON_BIN" "$@"
}
case ${DP_ENABLE_PYTORCH^^} in
    TRUE|ON|YES|1) torch=(--group "$PYTORCH_DEPENDENCY_GROUP" --torch-backend "$PYTORCH_TORCH_BACKEND") ;;
    FALSE|OFF|NO|0) torch=() ;;
    *) echo "Invalid DP_ENABLE_PYTORCH: $DP_ENABLE_PYTORCH" >&2; exit 2 ;;
esac

if [[ $1 == build ]]; then
    case $DP_VARIANT in
        cuda)
            if ! command -v nvcc >/dev/null; then
                tools/build/install_cuda.sh
                export PATH="/usr/local/cuda-$CUDA_VERSION/bin:$PATH"
            fi
            nvcc --version
            ;;
        cpu) ;;
        *) echo "Expected DP_VARIANT=cpu or cuda, got $DP_VARIANT" >&2; exit 2 ;;
    esac
    install_packages cmake ninja patchelf "${torch[@]}"
    tools/release/package_c.sh
    exit 0
fi

# A host can link the C interface without LibTorch or a CUDA runtime.
work=$(mktemp -d)
tar -xzf build/release/libdeepmd_c.tar.gz -C "$work"
package=$work/libdeepmd_c
gcc examples/deployment/native/infer_water.c -std=c99 -L "$package/lib" -I "$package/include" \
    -ldeepmd_c -Wl,-rpath,"$package/lib" -o "$work/infer_water"
ldd "$work/infer_water" | tee "$work/client.ldd"
if grep -Eq 'not found|libtorch|libc10|libdeepmd_op_cuda|libcuda(rt)?[.]so' "$work/client.ldd"; then
    exit 1
fi
if (( ${#torch[@]} == 0 )); then
    test ! -e "$package/lib/libdeepmd_runtime.so"
    test ! -e "$package/lib/libdeepmd_op_pt.so"
    exit 0
fi

DP_ENABLE_PYTORCH=0 install_packages "${torch[@]}" .
model="$PWD/tests/cases/deployment/inputs/deeppot_sea.yaml"
check="$PWD/tests/integration/packaging/c_consumer/check_water.py"
torch_dirs=$("$PYTHON_BIN" tools/build/torch_library_path.py)
cd "$work"

# Check the runtime supplied by the archive's installer.
"$package/download_libtorch.sh"
export LD_LIBRARY_PATH="$package/lib"
. "$package/libtorch_env.sh"
ldd -r "$package/lib/libdeepmd_runtime.so" "$package/lib/libdeepmd_op_pt.so" | tee runtime.ldd
if grep -Eq "not found|undefined symbol" runtime.ldd; then
    exit 1
fi
grep -Fq "$package/libtorch/lib/libtorch_cpu.so" runtime.ldd

# Python exports with its own LibTorch. The C client uses the verified runtime.
client_runtime=$LD_LIBRARY_PATH
LD_LIBRARY_PATH="$package/lib:$torch_dirs" "$PYTHON_BIN" "$check" "$model" "$client_runtime"
CONTAINER
