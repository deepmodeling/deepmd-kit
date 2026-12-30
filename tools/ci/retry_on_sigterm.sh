#!/bin/bash

# Retry only exit status 143, the conventional shell status for SIGTERM.
# Return all other statuses immediately.

set -u

if [ "$#" -lt 2 ]; then
	echo "Usage: $0 MAX_ATTEMPTS COMMAND [ARG ...]" >&2
	exit 2
fi

max_attempts=$1
shift

if ! [[ "$max_attempts" =~ ^[1-9][0-9]*$ ]]; then
	echo "MAX_ATTEMPTS must be a positive integer." >&2
	exit 2
fi

attempt=1
while true; do
	echo "Running command (attempt ${attempt}/${max_attempts}): $*"
	"$@"
	status=$?

	if [ "$status" -ne 143 ] || [ "$attempt" -ge "$max_attempts" ]; then
		exit "$status"
	fi

	echo "Command exited with status 143. Retrying in 2 seconds." >&2
	sleep 2
	attempt=$((attempt + 1))
done
