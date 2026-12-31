#!/bin/bash
# SPDX-License-Identifier: LGPL-3.0-or-later
# Collection and execution use identical targets and markers on every shard.
set -euo pipefail

ci=$(realpath "$(dirname "$0")")
root=$(realpath "$ci/../..")
reports="$root/build/reports"
mkdir -p "$reports"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"
markers='not mpi'
options=()
if [[ $DEVICE == cuda ]]; then
	markers+=' and not cpu_ci'
else
	markers+=' and not cuda_ci'
	if [[ $1 == run || $1 == distributed ]]; then
		export COVERAGE_FILE="$reports/.coverage.${2:-distributed}"
		options=(--cov=deepmd --cov=dpa_adapt --cov-config="$root/pyproject.toml" --cov-report=)
	fi
fi
case "$1" in
collect | run)
	CI_WHEEL_ID=$(sha256sum "$root/build/wheel/SHA256SUMS")
	export CI_WHEEL_ID=${CI_WHEEL_ID%% *}
	if [[ $DEVICE == cuda ]]; then
		options+=(--ignore="$root/tests/integration/ci")
	fi
	if [[ $1 == run ]]; then
		options+=("--junitxml=$reports/shard-$2.xml")
	fi
	python "$ci/ci_split.py" "$1" "$reports" "$2" -q -rs -p no:cacheprovider \
		-m "$markers" "$root/tests/python" "$root/tests/integration" \
		--ignore="$root/tests/integration/lammps" --ignore="$root/tests/integration/ipi" \
		--ignore="$root/tests/integration/distributed" --ignore="$root/tests/integration/nodejs" \
		--ignore="$root/tests/integration/packaging/test_neighbor_search.py" \
		--ignore="$root/tests/integration/packaging/test_lammps.py" "${options[@]}"
	if [[ $DEVICE == cpu && $1 == run ]]; then test -s "$COVERAGE_FILE"; fi
	;;
neighbors)
	python -m pytest -q -rs "$root/tests/integration/packaging/test_neighbor_search.py" \
		--junitxml="$reports/neighbor-search.xml"
	python "$ci/check_reports.py" --strict "$reports/neighbor-search.xml"
	;;
distributed)
	timeout 300 "$MPI_HOME/bin/mpiexec" -n 4 python "$ci/mpi.py"
	python -m pytest -q -rs "${options[@]}" -m "$markers" "$root/tests/integration/distributed" --junitxml="$reports/ddp.xml"
	python "$ci/check_reports.py" --strict "$reports/ddp.xml"
	;;
compile)
	suite="$root/tests/python/train/test_training.py"
	python -m pytest -q -rs "$suite::test_compiled_batch_shapes" \
		"$suite::test_compiled_varying_nframes_with_params" \
		--junitxml="$reports/compile.xml"
	python "$ci/check_reports.py" --strict --count 3 "$reports/compile.xml"
	;;
default)
	python -m pytest -q -rs --junitxml="$reports/default.xml" \
		"$root/tests/python/execution/kernels/test_so2_value_train.py::test_unsupported_value_dtypes_are_rejected" \
		"$root/tests/python/execution/kernels/dpa4c/test_selection.py::test_selective_compilation_preset_union_and_fallback"
	python "$ci/check_reports.py" --strict --count 3 "$reports/default.xml"
	;;
numpy)
	python -c 'from importlib.util import find_spec; assert find_spec("torch") is None'
	dp --help
	python -m pytest -q -rs --junitxml="$reports/numpy.xml" \
		"$root/tests/python/cli/test_serialization_tree.py" \
		"$root/tests/python/config/test_argcheck_training.py" \
		"$root/tests/python/infer/test_deep_eval_serialize_api.py" \
		"$root/tests/python/infer/test_dpmodel_deep_eval_spin.py" \
		"$root/tests/python/infer/test_parameter_shorthand.py::test_integral_positions_preserve_fractional_inputs" \
		"$root/tests/python/infer/test_parameter_shorthand.py::test_batch_views_and_parameter_order[.dp]" \
		"$root/tests/python/models/test_dp_model.py" \
		"$root/tests/python/models/descriptors/dpa4/test_descrpt_dpa4.py::TestDescrptDPA4::test_geometric_symmetries_and_padding" \
		"$root/tests/python/models/descriptors/dpa1/test_dpa1_graph_model_energy.py::test_binding_sel_preserves_neighbor_selection"
	python "$ci/check_reports.py" --strict "$reports/numpy.xml"
	;;
*)
	echo "Unknown test selection: $1" >&2
	exit 2
	;;
esac
