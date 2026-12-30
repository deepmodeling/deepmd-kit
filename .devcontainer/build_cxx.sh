#!/bin/bash
set -ev

root=$(realpath "$(dirname "$0")/..")
. "${root}/source/install/build_parallel.sh"

cmake -S "${root}/source" -B "${root}/buildcxx" \
	-DENABLE_PYTORCH=ON \
	-DUSE_PT_PYTHON_LIBS=ON \
	-DPython_EXECUTABLE="${root}/.venv/bin/python" \
	-DCMAKE_INSTALL_PREFIX="${root}/dp" \
	-DLAMMPS_VERSION=stable_22Jul2025_update2 \
	-DCMAKE_BUILD_TYPE=Debug \
	-DBUILD_TESTING=ON
cmake --build "${root}/buildcxx"
cmake --install "${root}/buildcxx"
