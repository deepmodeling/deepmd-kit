#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generate native-spin DPA4 with a categorical charge and spin condition.

The default state [0, 1] and explicit state [1, 2] select different
embedding rows in both channels. Fixed random perturbations of the residual
projections make the responses distinguishable. The reference file records
both states for the C++ periodic and isolated systems and the LAMMPS cell.
"""

import numpy as np

from ...data import (
    nio,
)
from ...models.dpa4 import (
    native_spin_config,
)
from ...paths import (
    model_dir,
)
from ..expected import (
    write_expected_ref,
)
from .gen_common import (
    model_record,
    prepare_runtime,
)
from .native_spin import (
    check_native_spin_metadata,
    nio_reference,
)

_DEFAULT_CHG_SPIN = [0.0, 1.0]
_EXPLICIT_CHG_SPIN = [1.0, 2.0]

CHG_SPIN_CONFIG = native_spin_config()
CHG_SPIN_CONFIG["descriptor"].update(
    add_chg_spin_ebd=True, default_chg_spin=_DEFAULT_CHG_SPIN
)
_JITTER_SEED = 20260726


def main() -> None:
    prepare_runtime()

    from deepmd.export.serialization import (
        export_model_record,
    )

    archive = model_dir(create=True) / "deeppot_dpa4_spin_chgspin.pt2"
    data = model_record(CHG_SPIN_CONFIG, jitter_seed=_JITTER_SEED)
    print(f"Exporting to {archive}")  # noqa: T201
    export_model_record(str(archive), data, do_atomic_virial=True, lower_kind="graph")
    # A runtime condition and its default exercise distinct C++ calls.
    md = check_native_spin_metadata(archive, [], message_passing=True)
    assert md["dim_chg_spin"] == 2
    assert md["has_default_chg_spin"] is True
    assert md["default_chg_spin"] == _DEFAULT_CHG_SPIN

    from deepmd.infer import (
        DeepPot,
    )

    # A large LAMMPS cell keeps periodic images beyond the ghost cutoff.
    cells = {"pbc": nio.CELL, "nopbc": None, "lammps": (np.eye(3) * 13.0).reshape(1, 9)}
    system = nio.system(nio.COORDS)
    system.update(
        charge_spin=np.array(_DEFAULT_CHG_SPIN),
        other_charge_spin=np.array(_EXPLICIT_CHG_SPIN),
    )
    sections = {"system": system}
    energies = {}
    with DeepPot(str(archive)) as dp:
        assert dp.has_spin
        assert dp.get_dim_chg_spin() == 2
        for name, cell in cells.items():
            default = f"{name}_default"
            explicit = f"{name}_explicit"
            sections[default], energies[default] = nio_reference(
                dp, nio.COORDS, cell, default
            )
            sections[explicit], energies[explicit] = nio_reference(
                dp,
                nio.COORDS,
                cell,
                explicit,
                charge_spin=np.array([_EXPLICIT_CHG_SPIN]),
            )
            assert abs(energies[explicit] - energies[default]) > 1e-3, (
                f"{name}: charge and spin conditions must change the energy"
            )

        # Omission must select the stored state in both Python and the SDK.
        explicit_default, energy = nio_reference(
            dp,
            nio.COORDS,
            nio.CELL,
            "explicit default",
            charge_spin=np.array([_DEFAULT_CHG_SPIN]),
        )
        for key, arr in explicit_default.items():
            np.testing.assert_allclose(
                arr, sections["pbc_default"][key], rtol=1e-14, atol=1e-14
            )
        assert abs(energy - energies["pbc_default"]) < 1e-12
    write_expected_ref(archive.with_suffix(".expected"), sections, __file__)


if __name__ == "__main__":
    main()
