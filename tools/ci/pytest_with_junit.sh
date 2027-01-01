#!/bin/bash
# SPDX-License-Identifier: LGPL-3.0-or-later
# Validate the completed host run. Interrupted attempts remain available for diagnosis.
set -euo pipefail

ci=$(realpath "$(dirname "$0")")
reports=$(realpath -m "$ci/../../build/reports")
mkdir -p "$reports"
suite=$1
shift
run=$(mktemp -d "$reports/run.XXXXXX")
report="$run/$suite.partial.xml"
echo "Running $suite, report $report"
"$@" --junitxml="$report"
python "$ci/check_reports.py" --strict "$report"
mv "$report" "$run/$suite.xml"
