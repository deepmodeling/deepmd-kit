#!/bin/bash
set -ex

# With no arguments, build, generate all fixtures, and run CTest.
# The independent Kokkos job needs the installation and its graph fixtures.
MODE=${1:-all}
if [ "$#" -gt 1 ]; then
	echo "Usage: $0 [--build-only | --models-only=kokkos]" >&2
	exit 2
fi
case "$MODE" in
all | --build-only | --models-only=kokkos) ;;
*)
	echo "Usage: $0 [--build-only | --models-only=kokkos]" >&2
	exit 2
	;;
esac
ENABLE_PYTORCH=${ENABLE_PYTORCH:-TRUE}
case "${ENABLE_PYTORCH^^}" in
TRUE | ON | YES | 1) ENABLE_PYTORCH=TRUE ;;
FALSE | OFF | NO | 0) ENABLE_PYTORCH=FALSE ;;
*)
	echo "ENABLE_PYTORCH must be TRUE or FALSE." >&2
	exit 2
	;;
esac
if [ "$MODE" = "--models-only=kokkos" ]; then
	if [ "${DP_VARIANT:-}" != "cuda" ] || [ "$ENABLE_PYTORCH" != "TRUE" ]; then
		echo "Kokkos fixtures require DP_VARIANT=cuda and ENABLE_PYTORCH=TRUE." >&2
		exit 1
	fi
fi

SCRIPT_PATH=$(dirname "$(realpath -s "$0")")
. "${SCRIPT_PATH}/build_native.sh"
INSTALL_PREFIX=${SCRIPT_PATH}/../../dp_test
BUILD_TMP_DIR=${SCRIPT_PATH}/../build_tests
mkdir -p "${BUILD_TMP_DIR}"
cd "${BUILD_TMP_DIR}"
if [ "$MODE" != "--models-only=kokkos" ]; then
	BUILD_TESTING=TRUE
	if [ "$MODE" = "--build-only" ]; then
		BUILD_TESTING=FALSE
	fi
	build_native_sdk -ULAMMPS_SOURCE_ROOT \
		-D ENABLE_PYTORCH=$ENABLE_PYTORCH \
		-D USE_PT_PYTHON_LIBS=$ENABLE_PYTORCH \
		-D BUILD_TESTING:BOOL=${BUILD_TESTING} \
		-D LAMMPS_VERSION="${LAMMPS_VERSION:-stable_22Jul2025_update2}"
fi
test -f "${INSTALL_PREFIX}/lib/libdeepmd_c.so"
if [ "$ENABLE_PYTORCH" == "TRUE" ]; then
	test -f "${INSTALL_PREFIX}/lib/libdeepmd_op_pt.so"
	test -f "${INSTALL_PREFIX}/lib/libdeepmd_backend_ptexpt.so"
fi
if [ "$MODE" = "--build-only" ]; then
	exit 0
fi
if [ "$ENABLE_PYTORCH" == "TRUE" ]; then
	# Keep one timing record per generator, including successful runs. Each
	# invocation owns its directory and each parallel script owns its file.
	mkdir -p "${BUILD_TMP_DIR}/generator-reports"
	GENERATOR_REPORT_DIR=$(mktemp -d "${BUILD_TMP_DIR}/generator-reports/run.XXXXXX")
	run_generator_named() {
		local name=$1
		shift
		local start=$SECONDS status=0
		if env "${generator_env[@]}" python -u "$@"; then
			status=0
		else
			status=$?
		fi
		printf 'generator\tseconds\texit_status\n%s\t%s\t%s\n' \
			"$name" "$((SECONDS - start))" "$status" >"${GENERATOR_REPORT_DIR}/${name}.tsv"
		return "$status"
	}
	run_generator() {
		run_generator_named "$(basename "${1%.py}")" "$@"
	}
	# Python owns a complete runtime. Resolve its dependencies there even
	# when the invoking shell puts a different SDK on LD_LIBRARY_PATH.
	INFER_SCRIPT_PATH=${SCRIPT_PATH}/../tests/infer
	python_lib=$(python -c 'from deepmd.env import SHARED_LIB_DIR; print(SHARED_LIB_DIR)')
	generator_env=("LD_LIBRARY_PATH=${python_lib}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}")
	if echo "${CXXFLAGS:-}" | grep -q fsanitize=leak; then
		_LSAN_LIB=$(gcc -print-file-name=liblsan.so 2>/dev/null || true)
		if [ -n "${_LSAN_LIB}" ] && [ -f "${_LSAN_LIB}" ]; then
			# DP_GEN_UNDER_SANITIZER: explicit signal for gen scripts that need
			# to skip sanitizer-incompatible sections (e.g. gen_dpa2.py's
			# AOTInductor graph .pt2 eval, which can SEGV under the LSAN
			# runtime). Sniffing LD_PRELOAD inside the gen script is NOT
			# reliable: the sanitizer runtime removes its own entry from the
			# process environment during startup.
			generator_env+=("LD_PRELOAD=${_LSAN_LIB}" LSAN_OPTIONS=detect_leaks=0 DP_GEN_UNDER_SANITIZER=lsan)
		fi
	fi
	env "${generator_env[@]}" python -c '
from deepmd.pt_expt.runtime.cxx_op import has_op
for name in ("border_op", "border_op_backward"):
    if not has_op(name, namespace="deepmd_export"):
        raise RuntimeError(f"C++ fixtures require deepmd_export::{name} in the Python installation")
'
	if [ "$MODE" = "--models-only=kokkos" ]; then
		# Targeted regeneration invalidates the previous full fixture manifest.
		rm -f "${INFER_SCRIPT_PATH}/.pt-fixture-cache-manifest"
		# Leave the other C++ fixtures alone when reusing an existing build.
		rm -f ${INFER_SCRIPT_PATH}/deeppot_dpa4c_long_range*.pt2 \
			${INFER_SCRIPT_PATH}/deeppot_dpa4c_long_range*.pte \
			${INFER_SCRIPT_PATH}/deeppot_dpa4c_long_range*.expected
		run_generator ${INFER_SCRIPT_PATH}/gen_dpa4c_long_range.py --compressed-only
		run_generator ${INFER_SCRIPT_PATH}/gen_dpa4.py
		run_generator ${INFER_SCRIPT_PATH}/gen_dpa4c_canonical.py
		exit 0
	fi
	_FIXTURE_MANIFEST="${INFER_SCRIPT_PATH}/.pt-fixture-cache-manifest"
	# Reuse only the complete, content-addressed fixture set restored by CI.
	if [ "${DP_REUSE_GENERATED_PT_MODELS:-0}" = "1" ]; then
		if [ ! -s "${_FIXTURE_MANIFEST}" ]; then
			echo "ERROR: PT fixture cache hit without a non-empty manifest" >&2
			exit 1
		fi
		while IFS= read -r fixture || [ -n "${fixture}" ]; do
			[ -n "${fixture}" ] || continue
			if [ ! -f "${INFER_SCRIPT_PATH}/${fixture}" ]; then
				echo "ERROR: cached PT fixture is missing: ${fixture}" >&2
				exit 1
			fi
		done <"${_FIXTURE_MANIFEST}"
		echo "Reusing $(wc -l <"${_FIXTURE_MANIFEST}") cached PT fixture files"
	else
		# Remove stale generated model files so they can't be accidentally reused
		# if gen scripts change format or the code version changes.
		rm -f ${INFER_SCRIPT_PATH}/*.pt2 ${INFER_SCRIPT_PATH}/*.pte \
			${INFER_SCRIPT_PATH}/*.expected "${_FIXTURE_MANIFEST}"
		# Refill the first three generator slots instead of leaving two idle
		# behind the long DPA2 export. DPA3 and DPA4 have no input dependency
		# on these generators and write distinct fixtures. Keep at most three
		# processes in this phase; do not add both on top of the initial batch.
		# Wait on each PID separately so any failure is caught by set -e.
		run_generator ${INFER_SCRIPT_PATH}/gen_sea.py &
		PID1=$!
		run_generator ${INFER_SCRIPT_PATH}/gen_dpa1.py &
		PID2=$!
		run_generator ${INFER_SCRIPT_PATH}/gen_dpa2.py &
		PID3=$!
		wait $PID1
		run_generator ${INFER_SCRIPT_PATH}/gen_dpa4.py &
		PID9=$!
		wait $PID2
		run_generator ${INFER_SCRIPT_PATH}/gen_dpa3.py &
		PID4=$!
		wait $PID3
		wait $PID9
		wait $PID4

		run_generator ${INFER_SCRIPT_PATH}/gen_fparam_aparam.py &
		PID5=$!
		run_generator ${INFER_SCRIPT_PATH}/gen_model_devi.py &
		PID6=$!
		run_generator ${INFER_SCRIPT_PATH}/gen_chg_spin.py &
		PID9=$!
		# DPA1 completed above; its archive-reuse consumer needs no other
		# producer. Fill the fourth slot freed by moving DPA3 into the first phase.
		run_generator ${INFER_SCRIPT_PATH}/gen_dpa1_pairexcl.py --reuse-dpa1 &
		PID10=$!
		wait $PID5
		wait $PID6
		wait $PID9
		wait $PID10

		# Keep both producers parallel, but compile the shared DPA1 spin model in
		# model-devi's shorter branch, rather than repeating it on gen_spin's
		# critical path. Finalize only after both producers succeed. Distinct
		# report names retain both phases without overwriting their timings.
		run_generator_named gen_spin_dpa3 ${INFER_SCRIPT_PATH}/gen_spin.py --dpa3-only &
		PID7=$!
		run_generator ${INFER_SCRIPT_PATH}/gen_spin_model_devi.py &
		PID8=$!
		run_generator ${INFER_SCRIPT_PATH}/gen_tensor.py &
		tensor_pid=$!
		wait $PID7
		wait $PID8
		wait "$tensor_pid"
		run_generator_named gen_spin_reuse ${INFER_SCRIPT_PATH}/gen_spin.py --reuse-model-devi
		# Both DPA3 producers must finish before corrupting copies of their
		# nested communication programs for the load-failure cases.
		run_generator ${INFER_SCRIPT_PATH}/gen_corrupt_with_comm.py

		# Cover native spin with and without model-level pair exclusion.
		run_generator ${INFER_SCRIPT_PATH}/gen_dpa4_spin.py &
		PID11=$!
		# Exercise a linear composition with analytical ZBL repulsion.
		run_generator ${INFER_SCRIPT_PATH}/gen_dpa4_zbl.py &
		PID12=$!
		# The charge-conditioned model consumes DeepSpin::compute's charge_spin.
		run_generator ${INFER_SCRIPT_PATH}/gen_dpa4_spin_chgspin.py &
		PID13=$!
		# Cross-rank exchange also traverses the native-spin ZBL composition.
		run_generator ${INFER_SCRIPT_PATH}/gen_dpa4_spin_zbl.py &
		PID14=$!
		# The LAMMPS magnetic-force tests use a CPU-compatible DPA4C model.
		run_generator ${INFER_SCRIPT_PATH}/gen_dpa4c_spin_lmp.py &
		PID14B=$!
		# The parameterized native-spin graph calls CUDA-only operators.
		if [ "${DP_VARIANT}" = "cuda" ]; then
			run_generator ${INFER_SCRIPT_PATH}/gen_dpa4c_spin.py &
			PID15=$!
			# Compressed DPA4C, an energy and a native-spin model, on the compact
			# canonical lower: the only fixtures that reach the device-resident
			# entry points LAMMPS + Kokkos calls, with the replay of repeated
			# evaluations and a runtime charge state.
			run_generator ${INFER_SCRIPT_PATH}/gen_dpa4c_canonical.py &
			PID16=$!
		fi
		# DPA4C with a latent-charge long-range module: the uncompressed archive
		# takes the all-pairs topology of the graph lower; for the CUDA variant the
		# script also writes the compressed archive, whose compact canonical lower
		# reads the node positions.
		run_generator ${INFER_SCRIPT_PATH}/gen_dpa4c_long_range.py &
		PID17=$!
		wait $PID11
		wait $PID12
		wait $PID13
		wait $PID14
		wait $PID14B
		if [ "${DP_VARIANT}" = "cuda" ]; then
			wait $PID15
			wait $PID16
		fi
		wait $PID17
		# Only publish the cache manifest after successful model generation.
		for fixture in "${INFER_SCRIPT_PATH}"/*.pt2 "${INFER_SCRIPT_PATH}"/*.pte "${INFER_SCRIPT_PATH}"/*.expected; do
			[ -f "${fixture}" ] && basename "${fixture}"
		done | LC_ALL=C sort >"${_FIXTURE_MANIFEST}"
		if [ ! -s "${_FIXTURE_MANIFEST}" ]; then
			echo "ERROR: PT fixture generation produced no cacheable files" >&2
			exit 1
		fi
	fi
fi
# CTest exercises the SDK, including its coverage and sanitizer settings.
export LD_LIBRARY_PATH="${INSTALL_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
# CTest otherwise hides every successful gtest's per-case time. Passing a
# directory makes GoogleTest use each executable's name (lib, cc, c), so even
# a parallel CTest run cannot overwrite another executable's JSON report.
mkdir -p "${BUILD_TMP_DIR}/gtest-reports"
GTEST_REPORT_DIR=$(mktemp -d "${BUILD_TMP_DIR}/gtest-reports/run.XXXXXX")
export GTEST_OUTPUT=${GTEST_OUTPUT:-json:${GTEST_REPORT_DIR}/}
ctest --output-on-failure --output-junit "${GTEST_REPORT_DIR}/ctest.xml" --no-tests=error
