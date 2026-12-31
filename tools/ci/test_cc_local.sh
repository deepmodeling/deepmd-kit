#!/bin/bash
# SPDX-License-Identifier: LGPL-3.0-or-later
# Build deployment fixtures once for CTest and the host integrations.
set -euo pipefail

root=$(realpath "$(dirname "$0")/../..")
build=$(realpath -m -- "${BUILD_TMP_DIR:-"$root/build/native"}")
prefix=$(realpath -m -- "${INSTALL_PREFIX:-"$root/build/install"}")
. "$root/tools/ci/model_dir.sh"
. "$root/tools/build/build_parallel.sh"

if [[ $# == 0 ]]; then
	settings=(-DBUILD_TESTING=ON)
	if [[ -n ${DEEPMD_TEST_MODEL_DIR:-} ]]; then
		settings+=("-DDEEPMD_TEST_MODEL_DIR=$(realpath -m -- "$DEEPMD_TEST_MODEL_DIR")")
	fi
	BUILD_TMP_DIR="$build" INSTALL_PREFIX="$prefix" "$root/tools/build/build_cc.sh" "${settings[@]}"
elif [[ $1 != --installed || $# -gt 2 || ($# == 2 && $2 != cpu && $2 != cuda && $2 != lsan) ]]; then
	echo "Usage: $0 [--installed [cpu|cuda|lsan]]" >&2
	echo "--installed skips the SDK rebuild and reuses the configured build tree." >&2
	echo "Specify a CI suite to require the full SDK and its GoogleTest reports." >&2
	echo "Native CTest targets search the build tree first for runtime libraries." >&2
	exit 2
fi
for library in deepmd_c deepmd_op_pt deepmd_runtime; do
	test -f "$prefix/lib/lib$library.so"
done

if [[ ${DP_REUSE_GENERATED_PT_MODELS:-0} != 1 ]]; then
	cmake --build "$build" --target deepmd_test_models
fi
models=$(test_model_directory "$build")
test -s "$build/tests/models.txt"
while IFS= read -r model || [[ -n $model ]]; do
	if [[ ! -s $models/$model ]]; then
		echo "Missing generated test model: $models/$model" >&2
		exit 1
	fi
done <"$build/tests/models.txt"

mkdir -p "$build/reports"
report=$(mktemp -d "$build/reports/run.XXXXXX")
checks=(--strict)
if [[ $# == 2 ]]; then
	checks+=(--native "$2")
	# Discover the complete registration even if a runner has set GTEST_FILTER.
	for binary in "$build"/tests/cpp/*/runUnitTests_*; do
		"$binary" --gtest_list_tests '--gtest_filter=*' \
			--gtest_output="json:$report/${binary##*/}.list.json" >/dev/null
	done
	export GTEST_OUTPUT="json:$report/"
else
	export GTEST_OUTPUT=${GTEST_OUTPUT:-"json:$report/"}
fi
export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
ctest --test-dir "$build" -FA '.*' -E '^generate_models_' \
	--output-on-failure --output-junit "$report/ctest.xml" --no-tests=error
python "$root/tools/ci/check_reports.py" "${checks[@]}" "$report/ctest.xml"
