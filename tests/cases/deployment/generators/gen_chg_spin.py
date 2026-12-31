#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Export a DPA3 model with default and explicit charge-spin conditions."""

import numpy as np

from ...data.water import (
    six_atom_inputs,
)
from ...models.dpa3 import (
    deployment_config,
)
from ...paths import (
    model_dir,
)
from ..expected import (
    atomic_reference,
    check_reference,
    write_expected_ref,
)
from .gen_common import (
    model_record,
    prepare_runtime,
)


def main() -> None:
    prepare_runtime()

    config = deployment_config()
    config["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[0.0, 1.0])

    from deepmd.export.serialization import (
        deserialize_to_file,
    )
    from deepmd.infer import (
        DeepPot,
    )

    archive = model_dir(create=True) / "chg_spin.pt2"
    print(f"Exporting to {archive}")  # noqa: T201
    deserialize_to_file(str(archive), model_record(config), do_atomic_virial=True)
    coord, box, atype = six_atom_inputs()
    sections = {}
    explicit = np.array([[1.0, 2.0]], dtype=np.float64)
    with DeepPot(str(archive)) as dp:
        assert dp.get_dim_chg_spin() == 2
        for prefix, cell in (("", box), ("nopbc_", None)):
            for label, kwargs in (
                ("default", {}),
                ("explicit", {"charge_spin": explicit}),
            ):
                section = prefix + label
                e, f, v, ae, av = dp.eval(coord, cell, atype, atomic=True, **kwargs)
                check_reference("chg_spin", section, energy=e, force=f, virial=v)
                sections[section] = atomic_reference(ae, f, av)
    write_expected_ref(archive.with_suffix(".expected"), sections, __file__)


if __name__ == "__main__":
    main()
