#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Freeze the float32 native-spin DPA4C model for LAMMPS dpa4spin/kk."""

from ...models.dpa4c import (
    native_spin_config,
    native_spin_weights,
)
from ...paths import (
    model_dir,
)
from .gen_common import (
    source_model,
)


def main() -> None:
    from deepmd.deploy import (
        freeze,
    )
    from deepmd.device import (
        resolve_device,
    )

    if resolve_device().type != "cuda":
        raise ValueError("The dpa4spin/kk program requires a CUDA device")
    config = native_spin_config()
    config["descriptor"]["precision"] = "float32"
    config["fitting_net"].update(precision="float32", resnet_dt=False)
    model = source_model(
        {"model": native_spin_weights(config), "model_def_script": config}
    )
    model.min_nbor_dist = 0.5
    path = model_dir(create=True) / "deeppot_dpa4c_spin_lmp_kokkos.pt2"
    info = freeze(model, path, compression="required").info
    assert info.compression and info.spin_scheme == "native"
    assert not info.bounded_neighbors
    assert any(entry.layout == "candidates" for entry in info.entries)
    for entry in info.entries:
        assert entry.device == "cuda"
        assert {
            "energy",
            "force",
            "force_mag",
            "virial",
            "atom_virial",
        } <= entry.output_specs.keys()


if __name__ == "__main__":
    main()
