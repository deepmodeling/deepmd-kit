#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Corrupt only the domain programs of otherwise intact deployment fixtures."""

from ...paths import (
    model_dir,
)


def main() -> None:
    from deepmd.deploy.package import (
        open_package,
        write,
    )

    directory = model_dir()
    for stem in ("deeppot_dpa3_mpi", "deeppot_dpa3_spin_mpi"):
        programs = []
        with open_package(directory / f"{stem}.pt2") as package:
            info = package.info
            assert {entry.layout for entry in info.entries} >= {"candidates", "domain"}
            for entry in info.entries:
                with package.open_program(entry) as source:
                    data = source.read()
                # Keep the declared byte count valid to isolate loader failure.
                programs.append(bytes(len(data)) if entry.layout == "domain" else data)
        write(directory / f"{stem}_corrupt_with_comm.pt2", info, tuple(programs))


if __name__ == "__main__":
    main()
