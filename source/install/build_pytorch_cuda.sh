#!/bin/sh
# SPDX-License-Identifier: LGPL-3.0-or-later
set -eu

: "${CUDA_HOME:?Set CUDA_HOME to the CUDA toolkit directory}"
cd "$(dirname "$0")/../.."
export CUDA_PATH="$CUDA_HOME"
export CUDAToolkit_ROOT="$CUDA_HOME"
export CUDACXX="$CUDA_HOME/bin/nvcc"
export PATH="$CUDA_HOME/bin:$PATH"
export PYTORCH_ROOT="$(python -c 'import torch; print(torch.__path__[0])')"
torch_cuda=$(python -c 'import torch; print(torch.version.cuda)')
if ! "$CUDACXX" --version | grep -Fq "release $torch_cuda,"; then
	echo "Select a CUDA toolkit matching PyTorch (torch.version.cuda=$torch_cuda)." >&2
	exit 1
fi
CMAKE_ARGS="${CMAKE_ARGS:+$CMAKE_ARGS }-DCMAKE_CUDA_COMPILER=\"$CUDACXX\"" SKBUILD_BUILD_DIR="" \
	DP_VARIANT=cuda DP_ENABLE_PYTORCH=1 DP_ENABLE_TENSORFLOW=0 python -m pip install -Cbuild-dir= '.[torch]' "$@"
