# Source this file before configuring and building. CMake propagates the
# exported limit to nested builds as well as the selected build tool.
CMAKE_BUILD_PARALLEL_LEVEL=$(
	case ${CMAKE_BUILD_PARALLEL_LEVEL:-} in
	0* | *[!0-9]*)
		echo "CMAKE_BUILD_PARALLEL_LEVEL must be a positive integer, got '${CMAKE_BUILD_PARALLEL_LEVEL}'." >&2
		exit 1
		;;
	esac

	# Thread limits for the test executables do not constrain the build.
	unset OMP_NUM_THREADS OMP_THREAD_LIMIT
	if command -v nproc >/dev/null 2>&1; then
		jobs=$(nproc)
	else
		jobs=$(getconf _NPROCESSORS_ONLN)
	fi
	if [ -n "${CMAKE_BUILD_PARALLEL_LEVEL:-}" ] && [ "$CMAKE_BUILD_PARALLEL_LEVEL" -lt "$jobs" ]; then
		jobs=$CMAKE_BUILD_PARALLEL_LEVEL
	fi

	# Older nproc versions honor CPU affinity but ignore cgroup v2 quotas.
	# Each ancestor of the current cgroup can impose a tighter limit.
	if [ -r /sys/fs/cgroup/cgroup.controllers ]; then
		group=/sys/fs/cgroup$(sed -n 's/^0:://p' /proc/self/cgroup)
		while [ "$group" != /sys/fs ]; do
			if [ -r "$group/cpu.max" ]; then
				read -r quota period <"$group/cpu.max"
				if [ "$quota" != max ] && [ "$((quota / period))" -lt "$jobs" ]; then
					jobs=$((quota / period))
				fi
			fi
			group=${group%/*}
		done
	fi
	if [ "$jobs" -lt 1 ]; then
		jobs=1
	fi
	printf '%s\n' "$jobs"
) || return 1
export CMAKE_BUILD_PARALLEL_LEVEL
