#!/bin/bash
# Install the CUDA compiler and headers for manylinux_2_28 release builds.
set -euo pipefail

if [[ -z ${CUDA_VERSION:-} || $(uname -m) != x86_64 ]]; then
	exit 0
fi
version=${CUDA_VERSION/./-}
yum config-manager --add-repo https://developer.download.nvidia.com/compute/cuda/repos/rhel8/x86_64/cuda-rhel8.repo
yum install -y "cuda-nvcc-$version" "cuda-cudart-devel-$version" "cuda-cccl-$version"
"/usr/local/cuda-$CUDA_VERSION/bin/nvcc" --version
