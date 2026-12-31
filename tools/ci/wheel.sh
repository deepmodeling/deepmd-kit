#!/bin/bash
# SPDX-License-Identifier: LGPL-3.0-or-later
# Build and install in an isolated environment, or install the exact shard inputs.
set -euo pipefail

root=$(realpath "$(dirname "$0")/../..")
cd "$root"
ci=$root/tools/ci
wheelhouse=$root/build/wheel
mode=${1:?Expected python, native, compile or shard}
. "$root/tools/build/build_parallel.sh"

# Resolve the architecture from the selected Torch before installing DeePMD.
cuda_architecture() {
	python - <<'PYTHON'
import torch

assert torch.version.cuda is not None and torch.version.hip is None, torch.__version__
print("%d.%d" % torch.cuda.get_device_capability())
PYTHON
}

# Verify the full set of installation inputs before reading the CUDA selection.
wheel_manifest() (
	cd "$wheelhouse"
	files=(./*.whl requirements.txt)
	if [[ $DEVICE == cuda ]]; then files+=(architecture.txt cuda-version.txt); fi
	sha256sum "${files[@]}"
)

if [[ $mode == shard ]]; then
	wheel_manifest | diff -u "$wheelhouse/SHA256SUMS" -
fi

extras=test
settings=()
torch=(--group pin_pytorch)
if [[ $DEVICE == cuda ]]; then
	if [[ $mode == shard ]]; then
		toolkit=$(cat "$wheelhouse/cuda-version.txt")
	elif [[ $mode == compile ]]; then
		toolkit=$("$ci/cuda_version.sh")
	else
		toolkit=${CUDA_VERSION:?Set CUDA_VERSION to the installed toolkit version}
	fi
	torch+=(--torch-backend "cu${toolkit/./}")
	extras+=",cu${toolkit%%.*}"
else
	torch+=(--torch-backend cpu)
fi

if [[ $mode == shard ]]; then
	"$ci/uv_with_retry.sh" pip install "${torch[@]}" -r "$wheelhouse/requirements.txt" "$wheelhouse"/*.whl
	if [[ $DEVICE == cuda ]]; then
		capability=$(cuda_architecture)
		test "$capability" = "$(cat "$wheelhouse/architecture.txt")"
	fi
else
	case "$mode" in
	python)
		if [[ $DEVICE == cuda ]]; then
			settings=(
				-Ccmake.define.DEEPMD_ENABLE_DPA4_FP64=ON
				-Ccmake.define.DEEPMD_ENABLE_DPA4_ALL_SHAPES=ON
			)
		else
			# Exercise the native build from the same archive as the NumPy install.
			settings+=("$root"/dist/*.tar.gz)
			extras+=,dpa-adapt
		fi
		;;
	native)
		extras+=,ipi
		export DP_BUILD_TESTING=1
		settings=(
			"-Cbuild-dir=$root/build/native"
			"-Ccmake.define.Python_EXECUTABLE=$(command -v python)"
			-Ccmake.define.BUILD_CPP_IF=ON
			-Ccmake.define.DEEPMD_INSTALL_SDK=ON
		)
		if [[ $DEVICE == cpu && ${CXXFLAGS:-} != *-fsanitize=leak* ]]; then
			settings+=(-Ccmake.define.DEEPMD_ENABLE_COVERAGE=ON -Ccmake.define.PACKAGE_C=ON)
		fi
		;;
	compile)
		export DP_ENABLE_PYTORCH=0 DP_VARIANT=cpu
		;;
	*)
		echo "Unknown wheel mode: $mode" >&2
		exit 2
		;;
	esac
	if [[ $mode != compile ]]; then
		extras+=,mpi
		"$ci/uv_with_retry.sh" pip install mpich "${torch[@]}"
		PYTORCH_ROOT=$(python -c 'import torch; print(torch.__path__[0])')
		export PYTORCH_ROOT
		if [[ $DEVICE == cuda ]]; then
			extras+=,nvalchemi
			TORCH_CUDA_ARCH_LIST=$(cuda_architecture)
			export TORCH_CUDA_ARCH_LIST CUDAARCHS="${TORCH_CUDA_ARCH_LIST/./}"
			mkdir -p "$wheelhouse"
			echo "$TORCH_CUDA_ARCH_LIST" >"$wheelhouse/architecture.txt"
			echo "$toolkit" >"$wheelhouse/cuda-version.txt"
		fi
	fi
	"$ci/uv_with_retry.sh" build --wheel --python "$(command -v python)" -o "$wheelhouse" "${settings[@]}"
	wheels=("$wheelhouse"/*.whl)
	test "${#wheels[@]}" = 1
	sha256sum "${wheels[0]}"
	"$ci/uv_with_retry.sh" pip install "${torch[@]}" "deepmd-kit[$extras] @ file://${wheels[0]}"
	if [[ $mode == native ]]; then
		cmake --install "$root/build/native" --component sdk --prefix "$root/build/install"
		# The SDK lives outside site-packages. Each host prepends its own SDK.
		if [[ -n ${GITHUB_ENV:-} ]]; then
			torch_dirs=$(python "$root/tools/build/torch_library_path.py")
			echo "LD_LIBRARY_PATH=$torch_dirs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" >>"$GITHUB_ENV"
		fi
	fi
	if [[ $mode == python ]]; then
		uv pip freeze --exclude deepmd-kit >"$wheelhouse/requirements.txt"
		wheel_manifest >"$wheelhouse/SHA256SUMS"
	fi
fi
if [[ ${CXXFLAGS:-} == *-fsanitize=leak* ]]; then
	LD_PRELOAD=$(gcc -print-file-name=liblsan.so)
	export LD_PRELOAD LSAN_OPTIONS=detect_leaks=0
fi
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"
dp --version
python "$ci/verify_runtime.py" "$mode"
if [[ $DEVICE == cuda && $DP_VARIANT != rocm && $mode != shard ]]; then
	report="$root/build/reports/neighbor-search.xml"
	python -m pytest -q -rs "$root/tests/integration/packaging/test_neighbor_search.py" --junitxml="$report"
	python "$ci/check_reports.py" --strict "$report"
fi
