#!/bin/bash
# SPDX-License-Identifier: LGPL-3.0-or-later
# Exercise CMake and both npm bindings with the same native test models.
set -euo pipefail

root=$(realpath "$(dirname "$0")/../..")
sdk=$(realpath -e -- "${INSTALL_PREFIX:-$root/build/install}")
native=$(realpath -e -- "${BUILD_TMP_DIR:-$root/build/native}")
. "$root/tools/ci/model_dir.sh"
models=$(test_model_directory "$native" "${DEEPMD_TEST_MODEL_DIR:-}")
water=$(realpath -e -- "${1:?Provide the prepared water example directory}")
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
# CMake accepts unknown install components. Stage the package in an empty
# directory so an earlier archive cannot satisfy the release installer.
DESTDIR="$app" cmake --install "$native" --component package_c
if [[ ! -f $app$native/libdeepmd_c/lib/libdeepmd_c.so ]]; then
	echo "Missing C package. Configure $native with -DPACKAGE_C=ON." >&2
	exit 1
fi
tar -czf "$app/libdeepmd_c.tar.gz" --exclude=.deepmd-package -C "$app$native" libdeepmd_c
cat >"$app/curl" <<'SH'
#!/bin/bash
set -eu
test "$*" = "-fL https://github.com/deepmodeling/deepmd-kit/releases/download/v4.0.0/libdeepmd_c.tar.gz -o libdeepmd_c.tar.gz"
cp "$(dirname "$0")/libdeepmd_c.tar.gz" libdeepmd_c.tar.gz
SH
chmod +x "$app/curl"
for variant in package release; do
	mkdir "$app/$variant"
	cd "$app/$variant"
	echo '{"private":true}' >package.json
	module="$PWD/node_modules/deepmd-kit"
	PATH="$app:$PATH" npm install --offline --prefix . --install-links "$pkg/$variant"
	if [[ $variant == release ]]; then
		mv "$module" "$app/relocated"
		module="$app/relocated"
		ldd "$module/build/Release/deepmd-kit.node" | grep -F "libdeepmd_c.so => $module/"
	else
		cp "$water/deployment/native/predict.cjs" .
		ln -s "$water/model.pt2" model.pt2
		node predict.cjs
	fi
	test ! -L "$module"
	node "$root/tests/integration/nodejs/test_deeppot.js" "$models/deeppot_sea.pt2" "$module"
done
