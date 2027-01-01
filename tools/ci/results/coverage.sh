#!/bin/bash
# SPDX-License-Identifier: LGPL-3.0-or-later
# Keep environments separate when mapping installed paths to source.
set -euo pipefail
plan="${1:?Select the validation plan}"
mkdir coverage
while read -r target; do
	export COVERAGE_FILE="$PWD/coverage/.coverage"
	paths=(evidence/evidence-*-"$target"-scientific*)
	for suite in applications neighbors; do
		if jq -e --arg t "$target" --arg s "$suite" '.targets[$t].suites | has($s)' "$plan" >/dev/null; then
			paths+=(evidence/evidence-*-"$target"-"$suite")
		fi
	done
	python -m coverage combine --keep "${paths[@]}"
	python -m coverage xml --include='src/python/deepmd/**,src/python/dpa_adapt/**' -o "coverage/$target.xml"
	mv "$COVERAGE_FILE" "$COVERAGE_FILE.$target"
done < <(jq -r '.targets | keys[]' "$plan")
