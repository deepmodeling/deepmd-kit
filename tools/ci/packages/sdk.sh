#!/bin/bash
# SPDX-License-Identifier: LGPL-3.0-or-later
# Build without a Git checkout or a Python Torch installation in the source tree.
set -euo pipefail

. tools/build/build_parallel.sh
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
source_dir=$(python -c 'import os, sys; from pathlib import Path; from tools.ci.packages.build import unpack_source; print(unpack_source(Path(sys.argv[1]), os.environ["GITHUB_SHA"]))' "$work")
version=$(python -c 'import tomllib; print(tomllib.load(open("tools/release/targets.toml", "rb"))["cu130"]["torch"].split("+")[0])')
curl -fsSL --retry 3 -o "$work/libtorch.zip" "https://download.pytorch.org/libtorch/cpu/libtorch-shared-with-deps-$version%2Bcpu.zip"
unzip -q "$work/libtorch.zip" -d "$work"
test "$(<"$work/libtorch/build-version")" = "$version+cpu"

cmake -S "$source_dir" -B "$work/cmake" -DCMAKE_BUILD_TYPE=Release \
	-DTorch_DIR="$work/libtorch/share/cmake/Torch" -DDEEPMD_NATIVE=cpu
cmake --build "$work/cmake" --target deepmd
cmake --install "$work/cmake" --component sdk --prefix "$PWD/sdk"
test -s sdk/lib/libdeepmd.so
test -s sdk/include/deepmd/c_api.h
