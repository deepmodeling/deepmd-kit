#!/bin/bash
# SPDX-License-Identifier: LGPL-3.0-or-later
# Check the complete registration before accepting the native run.
set -euo pipefail

ci=$(realpath "$(dirname "$0")")
build=$(realpath "${1:?Provide a configured CMake test build}")
mkdir -p "$build/reports"
report=$(mktemp -d "$build/reports/run.XXXXXX")
ctest --test-dir "$build" --show-only=json-v1 >"$report/registration.json"
ctest --test-dir "$build" --output-on-failure --no-tests=error --output-junit "$report/ctest.xml"
shift
python "$ci/check_reports.py" "$@" --registration "$report/registration.json" "$report/ctest.xml"
