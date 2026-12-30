#!/bin/bash
# SPDX-License-Identifier: LGPL-3.0-or-later
# Map site-packages to source files before handing coverage to the reporter.
set -euo pipefail

cd "$(dirname "$0")/../.."
export COVERAGE_FILE="$PWD/build/.coverage"
python -m coverage combine build/reports
python -m coverage xml --include='src/python/deepmd/**,src/python/dpa_adapt/**' -o build/coverage.xml
