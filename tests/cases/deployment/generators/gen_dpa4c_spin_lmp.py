#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generate native-spin LAMMPS fixtures with and without frame/atom parameters."""

from pathlib import (
    Path,
)

from ...models.dpa4c import (
    native_spin_config,
    native_spin_weights,
)
from ...paths import (
    model_dir,
)
from .native_spin import (
    freeze_native_spin,
)


def export(cfg: dict, path: Path) -> None:
    data = {"model": native_spin_weights(cfg), "model_def_script": cfg}
    freeze_native_spin(data, path)


if __name__ == "__main__":
    directory = model_dir(create=True)
    export(native_spin_config(), directory / "deeppot_dpa4c_spin_lmp.pt2")
    params = native_spin_config()
    params["fitting_net"].update(numb_fparam=2, numb_aparam=1)
    export(params, directory / "deeppot_dpa4c_spin_lmp_params.pt2")
