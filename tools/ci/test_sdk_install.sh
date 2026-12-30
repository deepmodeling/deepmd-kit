#!/bin/bash
# SPDX-License-Identifier: LGPL-3.0-or-later
set -euxo pipefail

source_dir=$(realpath "$(dirname "$0")/../..")
prefix=$(realpath "${1:?Provide the installed SDK prefix}")
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
unset DESTDIR
build=$work/build
sdk="$work/native sdk"
python=$work/python
package=$build/libdeepmd_c

check_uninstall() {
	test -f "$sdk/lib/libdeepmd_c.so"
	test ! -e "$sdk/deepmd"
	find "$@" -type f -exec sha256sum {} + >"$work/protected"
	cmake --build "$build" --target uninstall
	test "$(find "$sdk" ! -type d)" = "$sdk/user"
	sha256sum --check --quiet "$work/protected"
}

# Reuse the installed binaries with their final RPATHs. Only the temporary
# build tree generates install rules and owns an uninstall manifest.
cmake -S "$source_dir" -B "$build" -DENABLE_PYTORCH=OFF \
	-DCMAKE_INSTALL_PREFIX="$work/default" -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
	-DCMAKE_LIBRARY_OUTPUT_DIRECTORY="$prefix/lib" \
	-DCMAKE_RUNTIME_OUTPUT_DIRECTORY="$prefix/bin" \
	-DBUILD_PY_IF=ON -DDEEPMD_INSTALL_SDK=ON
cmake --install "$build" --component sdk --prefix "$sdk"
touch "$sdk/user"
cmake --install "$build" --prefix "$python"
test -f "$python/deepmd/lib/libdeepmd.so"
test ! -e "$python/lib"
grep -Fxq "INSTALL_PREFIX = $python" "$python/deepmd/lib/run_config.ini"
grep -Fq "$sdk" "$sdk/include/deepmd/version.h"

# Installing C clients into the SDK prefix preserves the SDK's C++ targets.
sha256sum "$sdk"/lib/cmake/DeePMD/*.cmake >"$work/exports"
cmake -S "$source_dir" -B "$work/client" -DDEEPMD_C_ROOT="$sdk" \
	-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_LIBRARY_OUTPUT_DIRECTORY="$prefix/lib" \
	-DCMAKE_RUNTIME_OUTPUT_DIRECTORY="$prefix/bin"
cmake --install "$work/client" --prefix "$sdk"
sha256sum --check --quiet "$work/exports"

# Reconfiguration changes the default component before the next installation.
cmake -S "$source_dir" -B "$build" -DBUILD_PY_IF=OFF -DPACKAGE_C=ON
check_uninstall "$python"

# The native default install also stages an independently owned C package.
cmake --install "$build" --prefix "$sdk"
test -f "$package/lib/libdeepmd_c.so"
check_uninstall "$python" "$package"
