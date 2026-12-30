#!/bin/bash
# SPDX-License-Identifier: LGPL-3.0-or-later
set -eu

# LAMMPS passes 0 for removal, 1 for installation and 2 for a source update.
mode=$1
if [[ $mode == 1 ]]; then
	source ./env.sh
	if ((lmp_version >= 20210831)) && [[ ! -e ../fix_ttm.cpp ]]; then
		echo "Enable EXTRA-FIX before USER-DEEPMD." >&2
		exit 1
	fi
fi

# All files in the staged package use LAMMPS's standard copy rules.
bash ../Install.sh "$mode"
if [[ $mode == 2 || ! -f ../Makefile.package ]]; then
	exit 0
fi

# Replace only this package's flags, including when the SDK prefix changes.
sed -i -e '/^PKG_.* # USER-DEEPMD$/d' ../Makefile.package
if [[ $mode == 1 ]]; then
	{
		printf 'PKG_INC +=%s # USER-DEEPMD\n' "$NNP_INC"
		printf 'PKG_PATH +=%s # USER-DEEPMD\n' "$NNP_PATH"
		printf 'PKG_LIB +=%s # USER-DEEPMD\n' "$NNP_LIB"
	} >>../Makefile.package
fi
