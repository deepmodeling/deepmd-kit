#!/bin/bash
# SPDX-License-Identifier: LGPL-3.0-or-later
set -euo pipefail

echo "include(\"$PWD/src/integrations/lammps/builtin.cmake\")" >>build/lammps/cmake/CMakeLists.txt
build="$RUNNER_TEMP/lammps-builtin-build"
cmake -S build/lammps/cmake -B "$build" -D CMAKE_PREFIX_PATH="$PWD/build/install" \
	-D BUILD_MPI=OFF -D PKG_KOKKOS=ON -D Kokkos_ENABLE_SERIAL=ON
# The registration pass must work without class-definition headers or version macros.
for header in src/integrations/lammps/pair_{deepmd,dpa4spin}_kokkos.h; do
	c++ -E -P -x c++ -DPAIR_CLASS -DLMP_KOKKOS "$header" >/dev/null
done
registry="$build/styles/style_pair.cpp"
for style in {deepmd,dpa4spin}/kk{,/host,/device}; do
	if ! sed -n '/^#ifdef LMP_KOKKOS$/,/^#endif/p' "$registry" | grep -F "add_builtin(\"$style\","; then
		echo "Missing Kokkos-guarded registration for $style" >&2
		exit 1
	fi
done
