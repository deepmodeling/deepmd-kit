#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generate native-spin LAMMPS fixtures with and without frame/atom parameters."""

import argparse
from pathlib import (
    Path,
)

from tests.cases.model_inputs.dpa4c import (
    native_spin_config,
    native_spin_weights,
)
from tests.integration.lammps.fixtures.systems import (
    magnetic_system,
)
from tests.support.deployment.artifacts.expected import (
    write_expected_ref,
)
from tests.support.deployment.artifacts.paths import (
    model_dir,
)
from tests.support.deployment.artifacts.predictions import (
    predict,
)
from tests.support.deployment.artifacts.source import (
    source_model,
)
from tests.support.deployment.spin.native_spin import (
    freeze_native_spin,
)


def export(cfg: dict, path: Path) -> None:
    data = {"model": native_spin_weights(cfg), "model_def_script": cfg}
    freeze_native_spin(data, path)


def export_kokkos() -> None:
    from deepmd.deploy import (
        freeze,
    )
    from deepmd.tensors.device import (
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
    path = model_dir(create=True) / "deeppot_dpa4c_spin_lmp_kokkos.pt2"
    from deepmd.infer import (
        open_session,
    )

    # The reference uses the same float32 weights before compression.
    sections = {}
    with open_session(model.to("cpu"), device="cpu") as session:
        for magnitude in (0.0, 1e-8, 0.2):
            box, coord, types, spin = magnetic_system(magnitude)
            values = predict(session, coord, box, types, spin=spin)
            sections[str(magnitude)] = dict(values)
    write_expected_ref(path.with_suffix(".expected"), sections, __file__)
    model.to(resolve_device())
    model.min_nbor_dist = 0.5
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kokkos", action="store_true")
    if parser.parse_args().kokkos:
        export_kokkos()
        return
    directory = model_dir(create=True)
    export(native_spin_config(), directory / "deeppot_dpa4c_spin_lmp.pt2")
    params = native_spin_config()
    params["fitting_net"].update(numb_fparam=2, numb_aparam=1)
    export(params, directory / "deeppot_dpa4c_spin_lmp_params.pt2")


if __name__ == "__main__":
    main()
