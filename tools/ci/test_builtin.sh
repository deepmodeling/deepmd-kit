#!/bin/bash
# SPDX-License-Identifier: LGPL-3.0-or-later
# Exercise the built-in styles without a plugin loader or an MPI host.
set -euo pipefail

root=$(realpath "$(dirname "$0")/../..")
sdk=$(realpath -e -- "${INSTALL_PREFIX:-$root/build/install}")
source_dir=$(realpath -e -- "${LAMMPS_SOURCE_ROOT:-$root/build/lammps}")
native=$(realpath -m -- "${BUILD_TMP_DIR:-$root/build/native}")
build="$native/hosts/builtin"
. "$root/tools/ci/model_dir.sh"
. "$root/tools/build/build_parallel.sh"
models=$(test_model_directory "$native" "${DEEPMD_TEST_MODEL_DIR:-}")

# Register the styles after LAMMPS defines its targets and style registry.
mkdir -p "$build"
hook="$build/deepmd-builtin.cmake"
echo "cmake_language(DEFER CALL include \"$root/src/integrations/lammps/builtin.cmake\")" >"$hook"
cmake -S "$source_dir/cmake" -B "$build" -DDeePMD_DIR="$sdk/lib/cmake/DeePMD" \
	-DCMAKE_PROJECT_lammps_INCLUDE="$hook" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=20 \
	-DBUILD_MPI=OFF -DPKG_SPIN=ON -DPKG_KOKKOS=ON -DKokkos_ENABLE_SERIAL=ON
cmake --build "$build" --target lmp

export LD_LIBRARY_PATH="$sdk/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unset LAMMPS_PLUGIN_PATH
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"
python -m deepmd skills example water
cd water
for style in {deepmd,dpa4spin}/kk{,/host,/device}; do
	echo "if \"\$(is_available(pair,$style)) == 0\" then \"quit 1\"" >>check.in
done
echo "include deployment/lammps/in.lammps" >>check.in
"$build/lmp" -in check.in -var model "$models/deeppot_sea.pt2" -var tag static -log static.log
python -m deepmd skills read lammps-deepmd assets/check_water.py >check_water.py
python check_water.py "$models/deeppot_sea.pt2" static
