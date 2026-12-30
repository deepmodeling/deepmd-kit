#!/bin/bash
# SPDX-License-Identifier: LGPL-3.0-or-later
# Test the SDK's plugin and executable from outside the checkout.
set -euo pipefail

ci=$(realpath "$(dirname "$0")")
root=$(realpath "$ci/../..")
sdk=${INSTALL_PREFIX:-"$root/build/install"}
export LAMMPS_PLUGIN_PATH="$sdk/lib/deepmd_lmp"
export DEEPMD_TEST_MODEL_DIR=${DEEPMD_TEST_MODEL_DIR:-"$root/build/native/tests/models"}
export LD_LIBRARY_PATH="$sdk/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$sdk/bin:$PATH"
cd "$(mktemp -d)"
coverage=()
if [[ $DEVICE == cpu ]]; then
	export COVERAGE_FILE="$root/build/reports/.coverage.hosts"
	coverage=(--cov=deepmd --cov-append --cov-config="$root/pyproject.toml" --cov-report=)
fi
"$ci/retry_on_sigterm.sh" 3 "$ci/pytest_with_junit.sh" lammps \
	python -m pytest -rs "${coverage[@]}" -m 'not kokkos' "$root/tests/integration/lammps"
"$ci/pytest_with_junit.sh" ipi python -m pytest -rs "${coverage[@]}" "$root/tests/integration/ipi"
