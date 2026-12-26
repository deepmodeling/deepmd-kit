#!/bin/sh
# SPDX-License-Identifier: LGPL-3.0-or-later
set -eu

: "${CUDA_HOME:?Set CUDA_HOME to the CUDA toolkit directory}"
python=$(command -v python)
case "$python" in
/*) ;;
*) python="$PWD/$python" ;;
esac
cd "$(dirname "$0")/../.."
export CUDA_PATH="$CUDA_HOME"
export CUDAToolkit_ROOT="$CUDA_HOME"
export CUDACXX="$CUDA_HOME/bin/nvcc"
export PATH="$CUDA_HOME/bin:$PATH"
if [ ! -x "$CUDACXX" ]; then
	echo "CUDA compiler not found or not executable: $CUDACXX" >&2
	exit 1
fi
export PYTORCH_ROOT="$("$python" -c 'import torch; print(torch.__path__[0])')"
torch_build=$("$python" -c 'from importlib.metadata import version; print(version("torch"))')
torch_cuda=$("$python" -c 'import torch; print(torch.version.cuda or "")')
if [ -z "$torch_cuda" ]; then
	echo "Install PyTorch with CUDA support." >&2
	exit 1
fi
if ! "$CUDACXX" --version | grep -Fq "release $torch_cuda,"; then
	echo "Select a CUDA toolkit matching PyTorch (torch.version.cuda=$torch_cuda)." >&2
	exit 1
fi
CMAKE_ARGS="${CMAKE_ARGS:+$CMAKE_ARGS }-DCMAKE_CUDA_COMPILER=\"$CUDACXX\"" SKBUILD_BUILD_DIR="" \
	DP_VARIANT=cuda DP_ENABLE_PYTORCH=1 DP_ENABLE_TENSORFLOW=0 "$python" -m pip install -Cbuild-dir= '.[torch]' "torch===$torch_build" "$@"
