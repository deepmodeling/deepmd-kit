#!/bin/bash
# SPDX-License-Identifier: LGPL-3.0-or-later
# Retry interrupted downloads. Resolver and build failures are terminal.
set -u

log=$(mktemp)
trap 'rm -f "$log"' EXIT
for attempt in 1 2 3; do
	uv "$@" 2>&1 | tee "$log"
	result=${PIPESTATUS[0]}
	if [[ $result == 0 || $attempt == 3 ]] || ! grep -qE \
		'error decoding response body|network timeout|I/O operation failed during extraction|Failed to download distribution' "$log"; then
		exit "$result"
	fi
	echo "Retrying the download in 5 s..." >&2
	sleep 5
done
