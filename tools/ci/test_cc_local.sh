#!/bin/bash
# SPDX-License-Identifier: LGPL-3.0-or-later
# Build deployment fixtures once for CTest and the host integrations.
set -euo pipefail

root=$(realpath "$(dirname "$0")/../..")
build=${BUILD_TMP_DIR:-"$root/build/native"}
prefix=${INSTALL_PREFIX:-"$root/build/install"}
models=${DEEPMD_TEST_MODEL_DIR:-"$build/tests/models"}
. "$root/tools/build/build_parallel.sh"

if [[ $# == 0 ]]; then
	BUILD_TMP_DIR="$build" INSTALL_PREFIX="$prefix" "$root/tools/build/build_cc.sh" \
		-DBUILD_TESTING=ON "-DDEEPMD_TEST_MODEL_DIR=$models"
elif [[ $# != 1 || $1 != --installed ]]; then
	echo "Usage: $0 [--installed]" >&2
	exit 2
fi
for library in deepmd_c deepmd_op_pt deepmd_runtime; do
	test -f "$prefix/lib/lib$library.so"
done

if [[ ${DP_REUSE_GENERATED_PT_MODELS:-0} != 1 ]]; then
	cmake --build "$build" --target deepmd_test_models
fi
test -s "$build/tests/models.txt"
while IFS= read -r model || [[ -n $model ]]; do
	if [[ ! -s $models/$model ]]; then
		echo "Missing generated test model: $models/$model" >&2
		exit 1
	fi
done <"$build/tests/models.txt"

export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p "$build/reports"
report=$(mktemp -d "$build/reports/run.XXXXXX")
export GTEST_OUTPUT=${GTEST_OUTPUT:-"json:$report/"}
ctest --test-dir "$build" -FA '.*' -E '^generate_models_' \
	--output-on-failure --output-junit "$report/ctest.xml" --no-tests=error
python "$root/tools/ci/check_reports.py" "$report/ctest.xml"
