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
attempts=1
if [[ $suite == lammps ]]; then attempts=3; fi

for ((attempt = 1; attempt <= attempts; attempt++)); do
	report="$run/$suite.attempt-$attempt.xml"
	echo "Running $suite (attempt $attempt/$attempts), report $report"
	if "$@" --junitxml="$report"; then
		python "$ci/check_reports.py" --strict "$report"
		mv "$report" "$run/$suite.xml"
		exit 0
	else
		status=$?
	fi
	if [[ $status != 143 || $attempt == "$attempts" ]]; then exit "$status"; fi
	echo "LAMMPS exited with status 143. Retrying in 2 seconds." >&2
	sleep 2
done
