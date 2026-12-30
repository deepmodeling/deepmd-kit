#!/bin/bash
# SPDX-License-Identifier: LGPL-3.0-or-later
# Standalone clients can supply an existing model directory. Tests that build
# fixtures must read the directory selected by that CMake configuration.
test_model_directory() {
	local directory=${2:-}
	if [[ -z $directory ]]; then
		IFS= read -r directory <"$1/tests/model_dir.txt" || return 1
	fi
	realpath -e -- "$directory"
}
