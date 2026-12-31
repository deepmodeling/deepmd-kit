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

# A client reconfiguration of the same build must preserve the SDK it imports.
find "$sdk" -type f -exec sha256sum {} + >"$work/original"
cmake -S "$source_dir" -B "$build" -DBUILD_PY_IF=OFF -DDEEPMD_C_ROOT="$sdk"
cmake --install "$build" --prefix "$sdk"
cmake --build "$build" --target uninstall
sha256sum --check --quiet "$work/original"

# Partial SDK components must fail before any client file is installed.
for file in "$sdk/lib/libdeepmd_ipi.so" "$sdk/lib/cmake/DeePMD/DeePMDConfig.cmake"; do
	mv "$file" "$work/missing"
	if cmake --install "$build" --prefix "$sdk" >"$work/conflict.log" 2>&1; then
		exit 1
	fi
	grep -q "Incomplete" "$work/conflict.log"
	mv "$work/missing" "$file"
done
sha256sum --check --quiet "$work/original"

# Validate both files and their parent directories before installing a client.
other="$work/standalone"
mkdir -p "$other/lib/cmake/DeePMD" "$other/share/licenses/DeePMD"
for conflict in "$other/lib/cmake/DeePMD/DeePMDTargets.cmake" "$other/share/licenses/DeePMD/LICENSE" "$other/bin"; do
	echo user >"$conflict"
	if cmake --install "$build" --prefix "$other" >"$work/conflict.log" 2>&1; then
		exit 1
	fi
	test "$(find "$other" ! -type d)" = "$conflict"
	grep -Fxq user "$conflict"
	rm "$conflict"
done

# Uninstall owns the original directory even if its alias is redirected.
ln -s "$other" "$work/alias"
cmake --install "$build" --prefix "$work/alias"
test -f "$other/bin/dp_ipi"
test -f "$other/lib/libdeepmd_ipi.so"
for license in LICENSE json.LICENSE; do
	cmp "$sdk/share/licenses/DeePMD/$license" "$other/share/licenses/DeePMD/$license"
done
cmake --install "$build" --prefix "$sdk"
cmake --install "$build" --prefix "$other"
if cmake --install "$build" --prefix "$work/second" >"$work/conflict.log" 2>&1; then
	exit 1
fi
test -z "$(find "$work/second" ! -type d)"
ln -sfn "$sdk" "$work/alias"
mv "$other" "$work/saved"
ln -s "$sdk" "$other"
if cmake --build "$build" --target uninstall >"$work/conflict.log" 2>&1; then
	exit 1
fi
rm "$other"
mv "$work/saved" "$other"
cmake --build "$build" --target uninstall
test -z "$(find "$other" ! -type d)"
sha256sum --check --quiet "$work/original"

# A DEEPMD_C_ROOT prefix using lib64 preserves its components without creating
# a parallel lib directory, detects partial lib64 components and supports both
# in-place and standalone client installations.
sdk64="$work/native sdk64"
cp -a "$sdk" "$sdk64"
mv "$sdk64/lib" "$sdk64/lib64"
find "$sdk64" -type f -exec sha256sum {} + >"$work/original64"
build64=$work/build64
cmake -S "$source_dir" -B "$build64" -DBUILD_PY_IF=OFF -DDEEPMD_C_ROOT="$sdk64" \
	-DCMAKE_INSTALL_PREFIX="$work/default64" \
	-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
	-DCMAKE_LIBRARY_OUTPUT_DIRECTORY="$prefix/lib" \
	-DCMAKE_RUNTIME_OUTPUT_DIRECTORY="$prefix/bin"
cmake --install "$build64" --prefix "$sdk64"
test ! -e "$sdk64/lib"
cmake --build "$build64" --target uninstall
sha256sum --check --quiet "$work/original64"

for file in "$sdk64/lib64/libdeepmd_ipi.so" "$sdk64/lib64/cmake/DeePMD/DeePMDConfig.cmake"; do
	mv "$file" "$work/missing"
	if cmake --install "$build64" --prefix "$sdk64" >"$work/conflict.log" 2>&1; then
		exit 1
	fi
	grep -q "Incomplete" "$work/conflict.log"
	test ! -e "$sdk64/lib"
	mv "$work/missing" "$file"
done
sha256sum --check --quiet "$work/original64"

# Adding a client beside a C-only lib64 prefix preserves its CMake exports.
rm "$sdk64/bin/dp_ipi" "$sdk64/lib64/libdeepmd_ipi.so"
find "$sdk64" -type f -exec sha256sum {} + >"$work/c_only64"
cmake --install "$build64" --prefix "$sdk64"
test -f "$sdk64/bin/dp_ipi"
test -f "$sdk64/lib/libdeepmd_ipi.so"
test ! -e "$sdk64/lib/cmake"
cmake --install "$build64" --prefix "$sdk64"
cmake --build "$build64" --target uninstall
test ! -e "$sdk64/bin/dp_ipi"
test ! -e "$sdk64/lib/libdeepmd_ipi.so"
sha256sum --check --quiet "$work/c_only64"

# A standalone client prefix still uses lib while targeting the lib64 library.
standalone64="$work/standalone64"
cmake --install "$build64" --prefix "$standalone64"
test -f "$standalone64/bin/dp_ipi"
test -f "$standalone64/lib/libdeepmd_ipi.so"
grep -Fq "$sdk64/lib64/libdeepmd_c.so" "$standalone64/lib/cmake/DeePMD/DeePMDTargets.cmake"
cmake --build "$build64" --target uninstall
test -z "$(find "$standalone64" ! -type d)"
sha256sum --check --quiet "$work/c_only64"

# Reconfiguration changes the default component before the next installation.
cmake -S "$source_dir" -B "$build" -UDEEPMD_C_ROOT -DPACKAGE_C=ON
check_uninstall "$python"

# The native default install also stages an independently owned C package.
cmake --install "$build" --prefix "$sdk"
test -f "$package/lib/libdeepmd_c.so"
check_uninstall "$python" "$package"
