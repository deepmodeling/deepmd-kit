#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Export two distinct virtual-spin models for model deviation tests."""

import os

import numpy as np
from gen_common import (
    export_yaml,
    prepare_runtime,
    print_cpp_spin_values,
    six_atom_inputs,
    six_atom_spins,
)


def main() -> None:
    prepare_runtime()
    base_dir = os.path.dirname(__file__)
    pt2_paths = []
    for idx in range(2):
        stem = os.path.join(base_dir, f"deeppot_dpa_spin_md{idx}")
        export_yaml(stem + ".yaml", stem + ".pt2")
        pt2_paths.append(stem + ".pt2")

    from deepmd.infer import (
        DeepPot,
    )

    coord, box, atype = six_atom_inputs()
    spin = six_atom_spins()

    for idx, pt2_path in enumerate(pt2_paths):
        dp = DeepPot(pt2_path)
        e, f, v, ae, av, fm, _ = dp.eval(coord, box, atype, atomic=True, spin=spin)
        print(f"\n// Model {idx} total energy: {e[0, 0]:.18e}")  # noqa: T201
        print_cpp_spin_values(f"Model {idx} reference values", ae, f, fm, v, av)

    # The LAMMPS reference uses two magnetic and two non-magnetic atoms.
    lmp_coord = np.array(
        [
            12.83,
            2.56,
            2.18,
            12.09,
            2.87,
            2.74,
            3.51,
            2.51,
            2.60,
            4.27,
            3.22,
            1.56,
        ],
        dtype=np.float64,
    )
    lmp_spin = np.array(
        [
            0,
            0,
            1.2737,
            0,
            0,
            1.2737,
            0,
            0,
            0,
            0,
            0,
            0,
        ],
        dtype=np.float64,
    )
    lmp_atype = [0, 0, 1, 1]
    lmp_box = np.array(
        [13.0, 0.0, 0.0, 0.0, 13.0, 0.0, 0.0, 0.0, 13.0], dtype=np.float64
    )

    print("\n// ---- LAMMPS 4-atom system (PBC) ----")  # noqa: T201
    for idx, pt2_path in enumerate(pt2_paths):
        dp = DeepPot(pt2_path)
        e, f, v, ae, av, fm, _ = dp.eval(
            lmp_coord, lmp_box, lmp_atype, atomic=True, spin=lmp_spin
        )
        print(f"\n// LAMMPS Model {idx} total energy: {e[0, 0]:.18e}")  # noqa: T201
        print(f"// LAMMPS Model {idx} force:")  # noqa: T201
        for ii in range(4):
            print(f"//   [{f[0, ii, 0]:.16e}, {f[0, ii, 1]:.16e}, {f[0, ii, 2]:.16e}]")  # noqa: T201
        print(f"// LAMMPS Model {idx} force_mag:")  # noqa: T201
        for ii in range(4):
            msg = (
                f"//   [{fm[0, ii, 0]:.16e}, {fm[0, ii, 1]:.16e}, {fm[0, ii, 2]:.16e}]"
            )
            print(msg)  # noqa: T201

    # NoPBC for LAMMPS
    print("\n// ---- LAMMPS 4-atom system (NoPBC) ----")  # noqa: T201
    for idx, pt2_path in enumerate(pt2_paths):
        dp = DeepPot(pt2_path)
        e, f, v, ae, av, fm, _ = dp.eval(
            lmp_coord, None, lmp_atype, atomic=True, spin=lmp_spin
        )
        print(f"\n// LAMMPS NoPBC Model {idx} total energy: {e[0, 0]:.18e}")  # noqa: T201
        print(f"// LAMMPS NoPBC Model {idx} force:")  # noqa: T201
        for ii in range(4):
            print(f"//   [{f[0, ii, 0]:.16e}, {f[0, ii, 1]:.16e}, {f[0, ii, 2]:.16e}]")  # noqa: T201
        print(f"// LAMMPS NoPBC Model {idx} force_mag:")  # noqa: T201
        for ii in range(4):
            msg = (
                f"//   [{fm[0, ii, 0]:.16e}, {fm[0, ii, 1]:.16e}, {fm[0, ii, 2]:.16e}]"
            )
            print(msg)  # noqa: T201

    print("\nDone!")  # noqa: T201


if __name__ == "__main__":
    main()
