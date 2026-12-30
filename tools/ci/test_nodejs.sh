#!/bin/bash
# SPDX-License-Identifier: LGPL-3.0-or-later
# Compile the consumer against the installed C API and reuse the CTest water model.
set -euo pipefail

root=$(realpath "$(dirname "$0")/../..")
sdk=${INSTALL_PREFIX:-"$root/build/install"}
models=${DEEPMD_TEST_MODEL_DIR:-"$root/build/native/tests/models"}
build="$root/build/nodejs"
report="$root/build/reports/nodejs.xml"
headers=$(node -p 'require("node:path").resolve(process.execPath, "../../include/node")')
test -f "$headers/node.h"
cmake -S "$root" -B "$build" -DDEEPMD_C_ROOT="$sdk" \
	-DBUILD_NODEJS_IF=ON -DBUILD_TESTING=ON -DCMAKE_CXX_STANDARD=20 \
	-DNODEJS_INCLUDE_DIRS="$headers" -DSWIG_EXECUTABLE="$(command -v swig)" \
	-DDEEPMD_TEST_MODEL_DIR="$models"
cmake --build "$build" --target deepmd_nodejs
export LD_LIBRARY_PATH="$sdk/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
ctest --test-dir "$build" -R '^test_nodejs$' --no-tests=error \
	--output-on-failure --output-junit "$report"
python "$root/tools/ci/check_reports.py" --strict "$report"
