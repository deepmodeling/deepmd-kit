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
. "$root/tools/build/versions.env"

# Resolve the architecture from the selected Torch before installing DeePMD.
cuda_architecture() {
	python - <<'PYTHON'
import torch

assert torch.version.cuda is not None and torch.version.hip is None, torch.__version__
print("%d.%d" % torch.cuda.get_device_capability())
PYTHON
}

extras=test,mpi
settings=()
torch=(--group pin_pytorch_cpu --torch-backend cpu)
if [[ $DEVICE == cuda ]]; then
	torch=(--group pin_pytorch_gpu)
	extras+=,cu12,nvalchemi
fi

if [[ $mode == shard ]]; then
	(cd "$wheelhouse" && sha256sum -c SHA256SUMS)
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
		fi
		;;
	native)
		extras+=,lmp,ipi
		export DP_BUILD_TESTING=1 DP_LAMMPS_VERSION="$LAMMPS_VERSION"
		settings=(
			"-Cbuild-dir=$root/build/native"
			"-Ccmake.define.Python_EXECUTABLE=$(command -v python)"
			-Ccmake.define.DEEPMD_INSTALL_SDK=ON
			-Cinstall.components=python
		)
		if [[ $DEVICE == cpu && ${CXXFLAGS:-} != *-fsanitize=leak* ]]; then
			settings+=(-Ccmake.define.DEEPMD_ENABLE_COVERAGE=ON)
		fi
		;;
	compile)
		capability=$(nvidia-smi --id=0 --query-gpu=compute_cap --format=csv,noheader)
		backend=cu128
		if ((${capability%%.*} < 8)); then backend=cu126; fi
		torch=(--group pin_pytorch_cpu --torch-backend "$backend" 'warp-lang<1.18')
		export DP_ENABLE_PYTORCH=0 DP_VARIANT=cpu
		extras=test
		;;
	*)
		echo "Unknown wheel mode: $mode" >&2
		exit 2
		;;
	esac
	"$ci/uv_with_retry.sh" pip install mpich "${torch[@]}"
	PYTORCH_ROOT=$(python -c 'import torch; print(torch.__path__[0])')
	export PYTORCH_ROOT
	if [[ $DEVICE == cuda && $mode != compile ]]; then
		nvcc --version
		TORCH_CUDA_ARCH_LIST=$(cuda_architecture)
		export TORCH_CUDA_ARCH_LIST CUDAARCHS="${TORCH_CUDA_ARCH_LIST/./}"
		mkdir -p "$wheelhouse"
		echo "$TORCH_CUDA_ARCH_LIST" >"$wheelhouse/architecture.txt"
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
		(cd "$wheelhouse" && sha256sum ./*.whl requirements.txt >SHA256SUMS)
	fi
fi
if [[ ${CXXFLAGS:-} == *-fsanitize=leak* ]]; then
	LD_PRELOAD=$(gcc -print-file-name=liblsan.so)
	export LD_PRELOAD LSAN_OPTIONS=detect_leaks=0
fi
cd "$(mktemp -d)"
dp --version
python "$ci/verify_runtime.py" "$mode"
