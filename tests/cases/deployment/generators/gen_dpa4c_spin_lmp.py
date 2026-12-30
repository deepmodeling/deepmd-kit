#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generate CPU native-spin LAMMPS fixtures with and without frame/atom parameters."""

from __future__ import (
    annotations,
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
)
from .native_spin import (
    check_native_spin_metadata,
)


def export(cfg: dict, path: str) -> None:
    from deepmd.export.serialization import (
        deserialize_to_file,
    )

    data = {"model": native_spin_weights(cfg), "model_def_script": cfg}
    print(f"Exporting {path}")  # noqa: T201
    deserialize_to_file(path, data, do_atomic_virial=True, lower_kind="graph")
    metadata = check_native_spin_metadata(path, [], message_passing=False)
    for key in ("fparam", "aparam"):
        assert metadata[f"dim_{key}"] == cfg["fitting_net"].get(f"numb_{key}", 0)
    assert metadata["dim_chg_spin"] == 0


if __name__ == "__main__":
    prepare_runtime()
    directory = model_dir(create=True)
    export(native_spin_config(), str(directory / "deeppot_dpa4c_spin_lmp.pt2"))
    params = native_spin_config()
    params["fitting_net"].update(numb_fparam=2, numb_aparam=1)
    export(params, str(directory / "deeppot_dpa4c_spin_lmp_params.pt2"))
