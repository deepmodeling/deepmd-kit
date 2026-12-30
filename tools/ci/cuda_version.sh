#!/bin/bash
# SPDX-License-Identifier: LGPL-3.0-or-later
# Match the compiler and PyTorch wheel to the GPU used by this test job.
set -euo pipefail

. "$(dirname "$0")/../build/versions.env"
gpu=$(nvidia-smi --id=0 --query-gpu=compute_cap,driver_version --format=csv,noheader,nounits)
IFS=", " read -r capability driver <<<"$gpu"
if ((${capability%%.*} < 8)); then
	# The cu126 distribution includes Volta device code.
	echo 12.6
elif ((${driver%%.*} < 580)); then
	echo 12.9
else
	echo "$CUDA_VERSION"
fi
