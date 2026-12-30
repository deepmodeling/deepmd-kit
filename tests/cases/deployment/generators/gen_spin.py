#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Export the virtual-spin fixtures and their native reference values.

Standalone execution exports all three models. CI runs ``--dpa3-only``
in parallel with ``gen_spin_model_devi.py``, then uses ``--reuse-model-devi``
to validate and reuse the same-weight model 0 for the baseline.
"""

import argparse
import os

from ...data.water import (
    six_atom_inputs,
    six_atom_spins,
)
from ...paths import (
    DEPLOYMENT_INPUTS,
    model_dir,
)
from .gen_common import (
    check_reference,
    export_yaml,
    prepare_runtime,
    reuse_pt2,
    write_expected_ref,
)


def main(*, dpa3_only: bool = False, reuse_model_devi: bool = False) -> None:
    if dpa3_only and reuse_model_devi:
        raise ValueError("dpa3_only and reuse_model_devi are mutually exclusive")

    prepare_runtime()
    base_dir = model_dir(create=True)
    yaml_path = str(DEPLOYMENT_INPUTS / "deeppot_dpa_spin.yaml")
    pt2_path = os.path.join(base_dir, "deeppot_dpa_spin.pt2")
    # Only the multi-rank DPA3 archive carries a communication program.
    dpa3_models = ("deeppot_dpa3_spin", "deeppot_dpa3_spin_mpi")

    if reuse_model_devi:
        from deepmd.dpmodel.serialization import (
            load_dp_model,
        )

        source = os.path.join(base_dir, "deeppot_dpa_spin_md0.pt2")
        for required in (source, *(base_dir / f"{stem}.pt2" for stem in dpa3_models)):
            if not os.path.isfile(required):
                raise FileNotFoundError(
                    "--reuse-model-devi requires gen_spin.py --dpa3-only and "
                    "gen_spin_model_devi.py to finish successfully in this run "
                    f"first; missing {required}"
                )
        reuse_pt2(source, pt2_path, load_dp_model(yaml_path), bounded_neighbors=True)
    else:
        if not dpa3_only:
            export_yaml(yaml_path, pt2_path)
        for stem in dpa3_models:
            export_yaml(
                str(DEPLOYMENT_INPUTS / f"{stem}.yaml"), str(base_dir / f"{stem}.pt2")
            )
        if dpa3_only:
            return

    from deepmd.infer import (
        DeepPot,
    )

    dp = DeepPot(pt2_path)

    coord, box, atype = six_atom_inputs()
    spin = six_atom_spins()

    sections = {}
    for section, cell in (("pbc", box), ("nopbc", None)):
        e, f, v, ae, av, fm, _ = dp.eval(coord, cell, atype, atomic=True, spin=spin)
        check_reference(
            "spin",
            section,
            energy=e,
            force=f,
            virial=v,
            force_mag=fm,
            atomic_energy=ae,
            atomic_virial=av,
        )
        sections[section] = {
            "expected_e": ae[0, :, 0],
            "expected_f": f[0],
            "expected_fm": fm[0],
            "expected_tot_v": v[0],
            "expected_atom_v": av[0],
        }
    ref_path = os.path.join(base_dir, "deeppot_dpa_spin.expected")
    write_expected_ref(
        ref_path,
        sections=sections,
        source_script=__file__,
    )
    print(f"Wrote {ref_path}")  # noqa: T201


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dpa3-only",
        action="store_true",
        help="export only the two DPA3 variants, without baseline references",
    )
    mode.add_argument(
        "--reuse-model-devi",
        action="store_true",
        help="reuse completed model 0 after both producers succeed, then evaluate",
    )
    args = parser.parse_args()
    main(dpa3_only=args.dpa3_only, reuse_model_devi=args.reuse_model_devi)
