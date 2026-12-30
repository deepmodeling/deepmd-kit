#!/bin/sh
# Install the LibTorch runtime for the extracted C package.
set -eu

root=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
destination=${1:-"$root"}
archive=${LIBTORCH_ARCHIVE:-"$root/libtorch.zip"}
url=$(cat "$root/libtorch.url")
mkdir -p "$destination"
destination=$(CDPATH='' cd -- "$destination" && pwd -P)

if [ ! -d "$destination/libtorch" ]; then
	if command -v curl >/dev/null; then
		curl -fL --retry 3 -o "$archive" "$url"
	else
		wget -O "$archive" "$url"
	fi
	if command -v unzip >/dev/null; then
		unzip -q -o "$archive" -d "$destination"
	else
		python=$(command -v python3 || command -v python)
		"$python" -m zipfile -e "$archive" "$destination"
	fi
fi
if [ ! -f "$destination/libtorch/lib/libtorch.so" ]; then
	echo "Missing $destination/libtorch/lib/libtorch.so" >&2
	exit 1
fi
# Escape the destination for a double-quoted, sourceable shell assignment.
directory=$(printf '%s' "$destination" | sed 's/["$`\\]/\\&/g')
printf 'export LD_LIBRARY_PATH="%s/libtorch/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"\n' \
	"$directory" >"$root/libtorch_env.sh"
echo "Run . \"$root/libtorch_env.sh\" before starting a model client."
