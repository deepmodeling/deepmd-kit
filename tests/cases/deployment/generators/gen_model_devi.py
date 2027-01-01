#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Export two SE-A models with different seeds and fitting widths for deviation tests.

Both models accept frame and atomic parameters and provide a default frame parameter.
"""

import copy

import numpy as np

from ...data.deviation import (
    deviation_statistics,
)
from ...data.water import (
    DEFAULT_FPARAM,
    oxygen_inputs,
)
from ...paths import (
    model_dir,
)
from ..expected import (
    write_expected_ref,
)
from .gen_common import (
    predict,
)


def main() -> None:
    config = {
        "type_map": ["O"],
        "descriptor": {
            "type": "se_e2_a",
            "sel": [60],
            "rcut": 6.0,
            "rcut_smth": 1.8,
            "neuron": [5, 10, 20],
            "axis_neuron": 8,
            "activation_function": "tanh",
            "resnet_dt": False,
            "type_one_side": True,
            "exclude_types": [],
            "set_davg_zero": False,
            "precision": "default",
            "trainable": True,
        },
        "fitting_net": {
            "type": "ener",
            "activation_function": "tanh",
            "resnet_dt": True,
            "numb_fparam": 1,
            "numb_aparam": 1,
            "default_fparam": [DEFAULT_FPARAM],
            "precision": "default",
            "atom_ener": [],
            "rcond": 0.001,
            "trainable": True,
            "use_aparam_as_mask": False,
        },
    }

    from deepmd.deploy import (
        freeze,
    )
    from deepmd.execution.bindings.factory import (
        get_model,
    )
    from deepmd.infer import (
        open_session,
    )

    directory = model_dir(create=True)
    coord, box, atype, fparam, aparam = oxygen_inputs()
    predictions = []
    override = []
    for index, (seed, width) in enumerate(((1, 5), (2, 10))):
        cfg = copy.deepcopy(config)
        cfg["descriptor"]["seed"] = seed
        cfg["fitting_net"].update(seed=seed, neuron=[width] * 3)
        archive = directory / f"model_devi_md{index}.pt2"
        freeze(get_model(cfg), archive)
        with open_session(archive) as session:
            predictions.append(
                predict(session, coord, box, atype, fparam=fparam, aparam=aparam)
            )
            override.append(
                predict(
                    session,
                    coord,
                    box,
                    atype,
                    fparam=np.array([0.5]),
                    aparam=aparam,
                )
            )

    def members(values: list) -> dict[str, np.ndarray]:
        first, second = values
        return {
            "e": first["energy"],
            "f": first["force"],
            "av": first["atom_virial"],
            "f2": second["force"],
            "av2": second["atom_virial"],
        }

    assert not np.allclose(predictions[1]["force"], override[1]["force"])
    statistics, _ = deviation_statistics(
        np.stack([value["force"][0] for value in predictions]),
        np.stack([value["virial"][0].reshape(9) for value in predictions]),
    )
    write_expected_ref(
        directory / "model_devi.expected",
        sections={
            "lammps": members(predictions),
            "override": members(override),
            "default": {
                "expected_md_f": statistics[1:],
                "expected_md_v": statistics[:1],
            },
        },
        source_script=__file__,
    )


if __name__ == "__main__":
    main()
