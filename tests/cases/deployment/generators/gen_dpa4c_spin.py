#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generate the native-spin DPA4C graph-route .pt2 test model.

The standalone DeepSpin tests use this double-precision CUDA model to
compare batched and individual predictions. Coordinates, spins and cells
are specified per frame. The caller can supply the frame parameters,
atomic parameters and charge state either per frame or once for reuse
across the batch.
"""

from pathlib import (
    Path,
)

import numpy as np

from ...data import (
    nio,
)
from ...models.dpa4c import (
    native_spin_config,
    native_spin_weights,
)
from ...paths import (
    model_dir,
)
from ..expected import (
    write_expected_ref,
)
from .gen_common import (
    prepare_runtime,
)
from .native_spin import (
    check_native_spin_metadata,
    nio_reference,
)

_FPARAM = np.array([[0.3, -0.2]], dtype=np.float64)
_APARAM = np.array([[0.1, -0.4, 0.7, -0.3, 0.5, 0.2]], dtype=np.float64).reshape(
    1, nio.NATOMS, 1
)

# A second frame the C++ suite evaluates alongside the first, to pin that
# the frames are answered independently rather than from the first alone.
_COORDS_ALT = np.array(
    [
        [1.2, 0.9, 1.3],
        [3.0, 1.6, 0.9],
        [1.5, 2.0, 1.2],
        [0.6, 1.0, 1.4],
        [3.4, 2.2, 1.5],
        [3.6, 0.5, 1.9],
    ],
    dtype=np.float64,
).reshape(1, nio.NATOMS, 3)

# The alternate state separates the two energy references by more than
# twice the single-precision tolerance so a frame broadcast cannot pass.
_DEFAULT_CHG_SPIN = np.array([[0.0, 1.0]], dtype=np.float64)
_OTHER_CHG_SPIN = np.array([[1.0, 4.0]], dtype=np.float64)


def _write_ref(archive: Path) -> None:
    """Evaluate the reference cases and write the C++ sidecar."""
    from deepmd.infer import (
        DeepPot,
    )

    cases = {
        "frame0": (nio.COORDS, _DEFAULT_CHG_SPIN),
        "frame1": (_COORDS_ALT, _DEFAULT_CHG_SPIN),
        "frame0_other_state": (nio.COORDS, _OTHER_CHG_SPIN),
    }
    system = nio.system(nio.COORDS)
    system.update(
        coord_alt=_COORDS_ALT,
        fparam=_FPARAM,
        aparam=_APARAM,
        charge_spin=_DEFAULT_CHG_SPIN,
        other_charge_spin=_OTHER_CHG_SPIN,
    )
    sections = {"system": system}
    energies = {}
    with DeepPot(str(archive)) as dp:
        assert dp.has_spin
        for name, (coords, charge_spin) in cases.items():
            sections[name], energies[name] = nio_reference(
                dp,
                coords,
                nio.CELL,
                name,
                fparam=_FPARAM,
                aparam=_APARAM,
                charge_spin=charge_spin,
            )

        implicit, _ = nio_reference(
            dp, nio.COORDS, nio.CELL, "implicit default", fparam=_FPARAM, aparam=_APARAM
        )
        for key, values in implicit.items():
            np.testing.assert_allclose(
                values, sections["frame0"][key], rtol=1e-14, atol=1e-14, equal_nan=False
            )

    assert abs(energies["frame1"] - energies["frame0"]) > 1e-6
    assert abs(energies["frame0_other_state"] - energies["frame0"]) > 2e-4
    write_expected_ref(archive.with_suffix(".expected"), sections, __file__)


def main() -> None:
    prepare_runtime()

    from deepmd.export.serialization import (
        deserialize_to_file,
    )

    archive = model_dir(create=True) / "deeppot_dpa4c_spin_graph.pt2"

    config = native_spin_config()
    config["descriptor"].update(
        add_chg_spin_ebd=True, default_chg_spin=_DEFAULT_CHG_SPIN[0].tolist()
    )
    config["fitting_net"].update(numb_fparam=2, numb_aparam=1)
    data = {"model": native_spin_weights(config), "model_def_script": config}

    print(f"Exporting to {archive}")  # noqa: T201
    deserialize_to_file(str(archive), data, do_atomic_virial=True, lower_kind="graph")

    md = check_native_spin_metadata(archive, [], message_passing=False)
    assert md["dim_fparam"] == 2
    assert md["dim_aparam"] == 1
    assert md["dim_chg_spin"] == 2
    _write_ref(archive)


if __name__ == "__main__":
    main()
