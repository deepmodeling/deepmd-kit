#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generate the native-spin DPA4C graph-route .pt2 test model.

The standalone DeepSpin tests use this double-precision CUDA model to
compare batched and individual predictions. Coordinates, spins and cells
are specified per frame. The caller can supply the frame parameters,
atomic parameters and charge state either per frame or once for reuse
across the batch.
"""

import os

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
from .gen_common import (
    prepare_runtime,
    write_expected_ref,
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

# The state the archive is frozen with, and one the caller asks for instead.
_DEFAULT_CHG_SPIN = np.array([[0.0, 1.0]], dtype=np.float64)
_OTHER_CHG_SPIN = np.array([[1.0, 2.0]], dtype=np.float64)


def _write_ref(pt2_path: str, ref_path: str) -> None:
    """Evaluate the reference cases and write the C++ sidecar."""
    from deepmd.infer import (
        DeepPot,
    )

    cases = {
        "frame0": (nio.COORDS, _DEFAULT_CHG_SPIN),
        "frame1": (_COORDS_ALT, _DEFAULT_CHG_SPIN),
        "frame0_other_state": (nio.COORDS, _OTHER_CHG_SPIN),
    }
    sections = {}
    energies = {}
    with DeepPot(pt2_path) as dp:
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

    # Anti-vacuity: the C++ regressions compare frames against each other and
    # states against each other, and both comparisons need a real difference.
    assert abs(energies["frame1"] - energies["frame0"]) > 1e-6, (
        "the two frames must differ, or a multi-frame call answered from the "
        "first frame alone would still match"
    )
    assert abs(energies["frame0_other_state"] - energies["frame0"]) > 1e-6, (
        "the two charge states must differ, or a call that ignored the "
        "requested state would still match"
    )

    write_expected_ref(
        ref_path,
        sections=sections,
        source_script=__file__,
    )
    print(f"Wrote {ref_path}")  # noqa: T201


def main() -> None:
    prepare_runtime()

    from deepmd.export.serialization import (
        deserialize_to_file,
    )

    base_dir = model_dir(create=True)
    pt2_path = os.path.join(base_dir, "deeppot_dpa4c_spin_graph.pt2")

    config = native_spin_config()
    config["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[0.0, 1.0])
    config["fitting_net"].update(numb_fparam=2, numb_aparam=1)
    data = {"model": native_spin_weights(config), "model_def_script": config}

    print(f"Exporting to {pt2_path} (lower_kind='graph') ...")  # noqa: T201
    deserialize_to_file(pt2_path, data, do_atomic_virial=True, lower_kind="graph")
    print("Export done.")  # noqa: T201

    md = check_native_spin_metadata(pt2_path, [], message_passing=False)
    assert md["dim_fparam"] == 2
    assert md["dim_aparam"] == 1
    assert md["dim_chg_spin"] == 2
    _write_ref(pt2_path, os.path.join(base_dir, "deeppot_dpa4c_spin_graph.expected"))

    print("\nDone!")  # noqa: T201


if __name__ == "__main__":
    main()
