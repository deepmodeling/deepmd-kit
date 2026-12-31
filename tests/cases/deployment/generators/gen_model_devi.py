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
    model_record,
    prepare_runtime,
)


def main() -> None:
    prepare_runtime()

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

    from deepmd.export.serialization import (
        deserialize_to_file,
    )
    from deepmd.infer import (
        DeepPot,
    )

    directory = model_dir(create=True)
    coord, box, atype, fparam, aparam = oxygen_inputs()
    predictions = []
    override = []
    for index, (seed, width) in enumerate(((1, 5), (2, 10))):
        cfg = copy.deepcopy(config)
        cfg["descriptor"]["seed"] = seed
        cfg["fitting_net"].update(seed=seed, neuron=[width] * 3)
        archive = str(directory / f"model_devi_md{index}.pt2")
        print(f"Exporting to {archive}")  # noqa: T201
        deserialize_to_file(archive, model_record(cfg), do_atomic_virial=True)
        with DeepPot(archive) as dp:
            predictions.append(
                dp.eval(coord, box, atype, fparam=fparam, aparam=aparam, atomic=True)
            )
            override.append(
                dp.eval(
                    coord,
                    box,
                    atype,
                    fparam=np.array([0.5]),
                    aparam=aparam,
                    atomic=True,
                )
            )

    def members(values: list) -> dict[str, np.ndarray]:
        (e, f, _, _, av), (_, f2, _, _, av2) = values
        return {"e": e, "f": f, "av": av, "f2": f2, "av2": av2}

    assert not np.allclose(predictions[1][1], override[1][1])
    (_, f0, v0, _, _), (_, f1, v1, _, _) = predictions
    statistics, _ = deviation_statistics(
        np.stack((f0[0], f1[0])), np.stack((v0[0], v1[0]))
    )
    write_expected_ref(
        directory / "model_devi.expected",
        sections={
            "lammps": members(predictions),
            "override": members(override),
            "default": {
                "expected_md_f": statistics[3:],
                "expected_md_v": statistics[:3],
            },
        },
        source_script=__file__,
    )


if __name__ == "__main__":
    main()
