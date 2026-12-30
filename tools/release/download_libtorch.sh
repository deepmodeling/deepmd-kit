#!/bin/sh
# Install the LibTorch runtime for the extracted C package.
set -eu

root=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
destination=${1:-"$root"}
version=$(cat "$root/libtorch.version")
mkdir -p "$destination"
destination=$(CDPATH='' cd -- "$destination" && pwd -P)

check_runtime() {
	libraries="libtorch.so libtorch_cpu.so libc10.so"
	case "$version" in
	*+cu*) libraries="$libraries libtorch_cuda.so libc10_cuda.so" ;;
	esac
	for lib in $libraries; do
		if [ ! -s "$1/lib/$lib" ]; then
			echo "Incomplete LibTorch installation at $1. Use an empty destination directory." >&2
			exit 1
		fi
	done
	if [ -n "$version" ] && [ "$(cat "$1/build-version")" != "$version" ]; then
		echo "Expected LibTorch $version at $1. Use an empty destination directory." >&2
		exit 1
	fi
}

if [ -e "$destination/libtorch" ]; then
	if [ -z "$version" ]; then
		echo "Cannot verify the existing LibTorch build. Use an empty destination directory." >&2
		exit 1
	fi
	check_runtime "$destination/libtorch"
else
	work=$(mktemp -d "$destination/.libtorch.XXXXXX")
	trap 'rm -rf "$work"' EXIT
	archive=${LIBTORCH_ARCHIVE:-"$work/libtorch.zip"}
	url=$(cat "$root/libtorch.url")
	if command -v curl >/dev/null; then
		curl -fL --retry 3 -o "$archive" "$url"
	else
		wget -O "$archive" "$url"
	fi
	if command -v unzip >/dev/null; then
		unzip -q "$archive" -d "$work"
	else
		python=$(command -v python3 || command -v python)
		"$python" -m zipfile -e "$archive" "$work"
	fi
	check_runtime "$work/libtorch"
	mv -T "$work/libtorch" "$destination/libtorch"
fi
# Escape the destination for a double-quoted, sourceable shell assignment.
directory=$(printf '%s' "$destination" | sed 's/["$`\\]/\\&/g')
printf 'export LD_LIBRARY_PATH="%s/libtorch/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"\n' \
	"$directory" >"$root/libtorch_env.sh"
echo "Run . \"$root/libtorch_env.sh\" before starting a model client."
