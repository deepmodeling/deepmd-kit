#!/bin/bash
# SPDX-License-Identifier: LGPL-3.0-or-later
# Keep environments separate when mapping installed paths to source.
set -euo pipefail
mkdir coverage
while read -r target; do
	export COVERAGE_FILE="$PWD/coverage/.coverage"
	python -m coverage combine --keep evidence/evidence-*-"$target"-scientific*
	python -m coverage xml --include='src/python/deepmd/**,src/python/dpa_adapt/**' -o "coverage/$target.xml"
	mv "$COVERAGE_FILE" "$COVERAGE_FILE.$target"
done < <(jq -r '.targets | keys[]' plan.json)
