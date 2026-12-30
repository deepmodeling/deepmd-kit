#!/bin/bash
# SPDX-License-Identifier: LGPL-3.0-or-later
# Exercise CMake and both npm bindings with the same native test models.
set -euo pipefail

root=$(realpath "$(dirname "$0")/../..")
sdk=$(realpath -e -- "${INSTALL_PREFIX:-$root/build/install}")
. "$root/tools/ci/model_dir.sh"
models=$(test_model_directory "${BUILD_TMP_DIR:-$root/build/native}" "${DEEPMD_TEST_MODEL_DIR:-}")
build="$root/build/nodejs"
report="$root/build/reports/nodejs.xml"
headers=$(node -p 'require("node:path").resolve(process.execPath, "../../include/node")')
test -f "$headers/node.h"
cmake -S "$root" -B "$build" -DDEEPMD_C_ROOT="$sdk" \
	-DBUILD_NODEJS_IF=ON -DBUILD_TESTING=ON -DCMAKE_CXX_STANDARD=20 \
	-DNODEJS_INCLUDE_DIRS="$headers" -DSWIG_EXECUTABLE="$(command -v swig)" \
	-DDEEPMD_TEST_MODEL_DIR="$models"
cmake --build "$build" --target deepmd_nodejs
ctest --test-dir "$build" -R '^test_nodejs$' --no-tests=error \
	--output-on-failure --output-junit "$report"
python "$root/tools/ci/check_reports.py" --strict "$report"

# An application may live anywhere relative to the SDK or the build directory.
app=$(mktemp -d)
trap 'rm -rf "$app"' EXIT
export npm_package_config_node_gyp_nodedir="${headers%/include/node}"
pkg="$build/integrations/nodejs"
python "$pkg/package/prepublish.py" 4.0.0
for variant in package release; do
	mkdir "$app/$variant"
	cd "$app/$variant"
	echo '{"private":true}' >package.json
	module="$PWD/node_modules/deepmd-kit"
	if [[ $variant == package ]]; then
		npm install --offline --prefix . --install-links "$pkg/package"
	else
		# Use the matching local SDK in place of the release download.
		npm install --offline --prefix . --install-links --ignore-scripts "$pkg/release"
		mkdir "$module/libdeepmd_c"
		cp -a "$sdk/include" "$sdk/lib" "$module/libdeepmd_c/"
		(cd "$module" && npm exec --offline -c 'node-gyp rebuild')
		mv "$module" "$app/relocated"
		module="$app/relocated"
		ldd "$module/build/Release/deepmd-kit.node" | grep -F "libdeepmd_c.so => $module/"
	fi
	test ! -L "$module"
	node "$root/tests/integration/nodejs/test_deeppot.js" "$models/deeppot_sea.pt2" "$module"
done
