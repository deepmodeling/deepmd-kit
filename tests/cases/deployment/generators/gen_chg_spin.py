#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Export a DPA3 model with default and explicit charge-spin conditions."""

import os

import numpy as np

from ...data.water import (
    six_atom_inputs,
)
from ...paths import (
    model_dir,
)
from .gen_common import (
    check_reference,
    model_record,
    prepare_runtime,
    write_expected_ref,
)
from .gen_dpa3 import (
    dpa3_config,
)


def main() -> None:
    prepare_runtime()

    config = dpa3_config()
    config["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[0.0, 1.0])

    from deepmd.export.serialization import (
        deserialize_to_file,
    )

    base_dir = model_dir(create=True)
    pt2_path = os.path.join(base_dir, "chg_spin.pt2")
    print(f"Exporting to {pt2_path} ...")  # noqa: T201
    deserialize_to_file(pt2_path, model_record(config), do_atomic_virial=True)

    from deepmd.infer import (
        DeepPot,
    )

    dp = DeepPot(pt2_path)

    dim = dp.session.get_dim_chg_spin()
    assert dim == 2, f"Expected dim_chg_spin == 2, got {dim}"
    print(f"dim_chg_spin = {dim}")  # noqa: T201

    coord, box, atype = six_atom_inputs()

    sections = {}
    explicit = np.array([[1.0, 2.0]], dtype=np.float64)
    for prefix, cell in (("", box), ("nopbc_", None)):
        energies = []
        for label, kwargs in (("default", {}), ("explicit", {"charge_spin": explicit})):
            section = prefix + label
            e, f, v, ae, av = dp.eval(coord, cell, atype, atomic=True, **kwargs)
            check_reference("chg_spin", section, energy=e, force=f, virial=v)
            sections[section] = {
                "expected_e": ae[0, :, 0],
                "expected_f": f[0],
                "expected_v": av[0],
            }
            energies.append(e)
        assert not np.allclose(*energies), "The charge state must affect the energy."

    ref_path = os.path.join(base_dir, "chg_spin.expected")
    write_expected_ref(ref_path, sections, source_script=__file__)
    print(f"Wrote {ref_path}")  # noqa: T201


if __name__ == "__main__":
    main()
