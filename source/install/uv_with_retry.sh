#!/bin/bash
# SPDX-License-Identifier: LGPL-3.0-or-later
# Retry a `uv` invocation when transient network or download errors occur.
# See also:
# https://github.com/astral-sh/uv/issues/2586
# https://github.com/astral-sh/uv/issues/3456
# https://github.com/astral-sh/uv/issues/3514
# https://github.com/astral-sh/uv/issues/4402

# Use longer default HTTP timeouts and internal retries so large CUDA wheels do
# not time out under slow runner links, while preserving explicit caller overrides.
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-120}"
export UV_HTTP_RETRIES="${UV_HTTP_RETRIES:-5}"

max_retries="${UV_RETRY_MAX:-3}"
retry_delay="${UV_RETRY_DELAY:-5}"

tmpdir=$(mktemp -d)
tmpstderr="${tmpdir}/stderr.log"
tmpfifo="${tmpdir}/stderr.fifo"
trap 'rm -rf "${tmpdir}"' EXIT

# Stream stderr live through a FIFO when supported (POSIX) so long `-v` builds
# remain visible in CI logs while `wait` guarantees stderr is flushed before grep.
use_fifo=0
if mkfifo "${tmpfifo}" 2>/dev/null; then
	use_fifo=1
fi

retryable_pattern="error decoding response body|network timeout|operation timed out|timed out|I/O operation failed during extraction|Failed to download|Failed to fetch|Request failed after|error sending request|connection reset|unexpected end of file|temporarily unavailable"

attempt=0
while true; do
	# Reset captured stderr on each attempt so a stale network error from an
	# earlier attempt cannot trigger a retry after a non-retryable failure.
	: > "${tmpstderr}"
	if [ "${use_fifo}" -eq 1 ]; then
		tee "${tmpstderr}" < "${tmpfifo}" >&2 &
		tee_pid=$!
		uv "$@" 2> "${tmpfifo}"
		exit_code=$?
		wait "${tee_pid}"
	else
		uv "$@" 2> "${tmpstderr}"
		exit_code=$?
		cat "${tmpstderr}" >&2
	fi

	if [ "${exit_code}" -eq 0 ]; then
		exit 0
	fi

	if grep -qE "${retryable_pattern}" "${tmpstderr}"; then
		if [ "${attempt}" -ge "${max_retries}" ]; then
			echo "Max retry (${max_retries}) reached, exiting..." >&2
			exit "${exit_code}"
		fi
		attempt=$((attempt + 1))
		echo "Retrying uv (${attempt}/${max_retries}) in ${retry_delay} s..." >&2
		sleep "${retry_delay}"
	else
		exit "${exit_code}"
	fi
done
