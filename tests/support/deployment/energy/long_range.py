#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generate long-range models and Python predictions for the native clients.

Default and explicit charge states are distinct predictions. Compressed
programs bind a single charge state at freeze time. Periodic programs
retain the reciprocal method of the source unless PME is requested.

The six atoms form groups separated by about 9 Å, beyond the descriptor
cutoff. Finite systems compare the default and an explicit charge state.
Periodic models compare an isolated cluster with the same coordinates in
a triclinic cell where the first group interacts across the boundary.
"""

import argparse
import copy
from pathlib import (
    Path,
)

import numpy as np

from tests.cases.data import (
    water,
)
from tests.cases.model_inputs.dpa4 import (
    dpa4_model_config,
)
from tests.support.deployment.artifacts.expected import (
    atomic_reference,
    write_expected_ref,
)
from tests.support.deployment.artifacts.paths import (
    model_dir,
)
from tests.support.deployment.artifacts.predictions import (
    predict,
)
from tests.support.deployment.artifacts.source import (
    model_record,
    source_model,
)

LONG_RANGE = {
    "type": "latent_charge",
    "channels": 1,
    "charge_net": {"neuron": [8, 8], "seed": 9},
    "kernel": {"type": "les", "alpha": 0.8},
    "charge_constraint": {"source": "charge_spin"},
}

# The uncompressed model is fp64, so that its references hold to the
# precision of the double C++ interface.
CONFIG = {
    "type_map": ["O", "H"],
    "descriptor": {
        "type": "dpa4c",
        "rcut": 4.0,
        "channels": 8,
        "lmax": 2,
        "n_radial": 4,
        "precision": "float64",
        "seed": 7,
        "add_chg_spin_ebd": True,
        "default_chg_spin": [0.0, 1.0],
    },
    "fitting_net": {"neuron": [8, 8], "precision": "float64", "seed": 7},
    "long_range": LONG_RANGE,
}

COMPRESSED_CONFIG = copy.deepcopy(CONFIG)
COMPRESSED_CONFIG["descriptor"].update(n_radial=8, precision="float32")
COMPRESSED_CONFIG["fitting_net"].update(
    neuron=[32, 32], activation_function="silu", resnet_dt=False, precision="float32"
)

# Jitters the zero-initialized arrays, among them the charge-state head of the
# descriptor, so that the charge state reaches the descriptor as well as the
# constraint.
_JITTER_SEED = 20261018

_ATYPES = (water.TYPE_OH - 1).astype(np.int32)
_COORDS = water.COORD[None]
_OTHER_CHG_SPIN = np.array([[1.0, 2.0]], dtype=np.float64)
# A triclinic cell, row-major with the lattice vectors as rows.
BOX = np.array(
    [[13.0, 0.0, 0.0], [0.6, 12.5, 0.0], [-0.4, 0.8, 13.5]], dtype=np.float64
).reshape(1, 9)


def _periodic(config: dict, *, bridged: bool = False) -> dict:
    """The configuration with a long-range module that serves periodic systems."""
    config = copy.deepcopy(config)
    config["long_range"]["periodic"] = True
    if bridged:
        config["bridging_method"] = "ZBL"
    return config


def _export(archive: Path, config: dict, *, compressed: bool = False) -> None:
    """Freeze one physical model and check its cell or charge response."""
    from deepmd.deploy import (
        freeze,
    )
    from deepmd.infer import (
        open_session,
    )

    model = source_model(model_record(config, jitter_seed=_JITTER_SEED))
    periodic = config["long_range"].get("periodic", False)
    if compressed:
        model.min_nbor_dist = 0.5
    artifact = freeze(
        model,
        archive,
        compression="required" if compressed else "off",
        periodic="pme" if periodic else "source",
    )
    assert bool(artifact.info.compression) == compressed
    if periodic:
        assert all(method["method"] == "pme" for method in artifact.info.periodic)
        cases = (("periodic", BOX, {}), ("cluster", None, {}))
    else:
        state = np.array([[0, 1]]) if compressed else _OTHER_CHG_SPIN
        cases = (("default", None, {}), ("explicit", None, {"charge_spin": state}))

    sections = {}
    energies = []
    with open_session(archive) as session:
        for name, box, conditions in cases:
            values = predict(session, _COORDS, box, _ATYPES, **conditions)
            assert all(np.isfinite(value).all() for value in values.values())
            energies.append(values["energy"].item())
            sections[name] = atomic_reference(values)

    if compressed and not periodic:
        for key, value in sections["default"].items():
            np.testing.assert_allclose(
                value, sections["explicit"][key], rtol=1e-6, atol=1e-6
            )
    else:
        assert abs(energies[1] - energies[0]) > 1e-3, (
            f"Insufficient energy response for {archive}: {energies}"
        )
    write_expected_ref(archive.with_suffix(".expected"), sections, __file__)


def _graph_models(directory: Path) -> None:
    """Generate finite and periodic models from each descriptor family."""
    config = dpa4_model_config()
    config["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[0.0, 1.0])
    config["long_range"] = copy.deepcopy(LONG_RANGE)
    for family, definition in (("dpa4c", CONFIG), ("dpa4", config)):
        prefix = f"deeppot_{family}_long_range"
        _export(directory / f"{prefix}.pt2", definition)
        _export(directory / f"{prefix}_periodic.pt2", _periodic(definition))
    _export(
        directory / "deeppot_dpa4c_long_range_periodic_bridged.pt2",
        _periodic(CONFIG, bridged=True),
    )


def _compressed_models(directory: Path) -> None:
    """Generate the three fixed-state CUDA programs."""
    for suffix, config in (
        ("", COMPRESSED_CONFIG),
        ("_periodic", _periodic(COMPRESSED_CONFIG)),
        ("_periodic_bridged", _periodic(COMPRESSED_CONFIG, bridged=True)),
    ):
        archive = directory / f"deeppot_dpa4c_long_range{suffix}_compressed.pt2"
        _export(archive, config, compressed=True)


TASKS = {"graph": _graph_models, "compressed": _compressed_models}


def main(task: str) -> None:
    from deepmd.tensors.device import (
        resolve_device,
    )

    if task == "compressed" and resolve_device().type != "cuda":
        raise ValueError("Compressed generation requires a CUDA device")
    TASKS[task](model_dir(create=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate long-range DPA4 and DPA4C test models and Python reference outputs."
    )
    parser.add_argument(
        "--task",
        choices=TASKS,
        required=True,
        help=("Periodic models use a mesh. Compressed models require a CUDA device."),
    )
    main(parser.parse_args().task)
