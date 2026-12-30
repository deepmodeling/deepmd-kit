#!/bin/bash
# Build the LAMMPS host with the plugin loader and Python bindings.
set -euo pipefail

root=$(realpath "$(dirname "$0")/../..")
. "$root/tools/build/build_parallel.sh"
build=${BUILD_TMP_DIR:-"$root/build/lammps"}
prefix=${INSTALL_PREFIX:-"$root/build/install"}
source_dir=${LAMMPS_SOURCE_ROOT:-}
if [[ -z $source_dir ]]; then
	if [[ -z ${LAMMPS_VERSION:-} ]]; then
		. "$root/tools/build/versions.env"
	fi
	source_dir="$build/lammps-$LAMMPS_VERSION"
	if [[ ! -f $source_dir/cmake/CMakeLists.txt ]]; then
		mkdir -p "$build"
		curl -fL --retry 3 -o "$build/lammps.tar.gz" \
			"https://github.com/lammps/lammps/archive/refs/tags/$LAMMPS_VERSION.tar.gz"
		tar -xzf "$build/lammps.tar.gz" -C "$build"
	fi
fi

cmake -S "$source_dir/cmake" -B "$build" -C "$source_dir/cmake/presets/all_off.cmake" \
	-DPKG_PLUGIN=ON -DPKG_SPIN=ON -DPKG_MOLECULE=ON \
	-DLAMMPS_EXCEPTIONS=ON -DBUILD_SHARED_LIBS=ON -DLAMMPS_INSTALL_RPATH=ON \
	-DCMAKE_INSTALL_PREFIX="$prefix" -DCMAKE_INSTALL_LIBDIR=lib "$@"
cmake --build "$build"
cmake --install "$build"
cmake --build "$build" --target install-python
