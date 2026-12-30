#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Export DPA3 fixtures for single-rank and multi-rank inference."""

import copy
import os

from ...paths import (
    model_dir,
)
from .gen_common import (
    derive_pair_exclude_pt2,
    model_record,
    prepare_runtime,
    write_dpa_reference,
)


def dpa3_config() -> dict:
    """Return the two-layer DPA3 configuration shared with charge-spin tests."""
    return {
        "type_map": ["O", "H"],
        "descriptor": {
            "type": "dpa3",
            "repflow": {
                "n_dim": 8,
                "e_dim": 5,
                "a_dim": 4,
                "nlayers": 2,
                "e_rcut": 6.0,
                "e_rcut_smth": 2.0,
                "e_sel": 30,
                "a_rcut": 4.0,
                "a_rcut_smth": 2.0,
                "a_sel": 20,
                "axis_neuron": 4,
                "update_angle": True,
                "update_style": "res_residual",
                "update_residual_init": "const",
                "smooth_edge_update": True,
            },
            "concat_output_tebd": True,
            "precision": "float64",
            "seed": 1,
        },
        "fitting_net": {"neuron": [5, 5, 5], "resnet_dt": True, "seed": 1},
    }


def main() -> None:
    prepare_runtime()

    from deepmd.export.serialization import (
        deserialize_to_file,
    )

    base_dir = model_dir(create=True)
    config = dpa3_config()

    pt2_path = os.path.join(base_dir, "deeppot_dpa3.pt2")
    print(f"Exporting to {pt2_path} ...")  # noqa: T201
    deserialize_to_file(pt2_path, model_record(config), do_atomic_virial=True)

    # The multi-rank LAMMPS fixture uses a nested AOTI program to exchange
    # ghost features between ranks instead of mapping them to local atoms.
    config_mpi = copy.deepcopy(config)
    config_mpi["descriptor"]["use_loc_mapping"] = False
    pt2_mpi_path = os.path.join(base_dir, "deeppot_dpa3_mpi.pt2")
    print(f"Exporting to {pt2_mpi_path} ...")  # noqa: T201
    deserialize_to_file(pt2_mpi_path, model_record(config_mpi), do_atomic_virial=True)

    # The model-level exclusion is metadata. The compiled lower and weights
    # match the multi-rank baseline in tests/integration/lammps/mpi/test_graph.py.
    pt2_pairexcl_mpi_path = os.path.join(base_dir, "deeppot_dpa3_pairexcl_mpi.pt2")
    print(  # noqa: T201
        f"Deriving {pt2_pairexcl_mpi_path} from {pt2_mpi_path} "
        "(pair_exclude_types patch, no recompile) ..."
    )
    derive_pair_exclude_pt2(pt2_mpi_path, pt2_pairexcl_mpi_path, [[0, 1]])

    # Exercise the same halo exchange in single precision.
    config_mpi_fp32 = copy.deepcopy(config_mpi)
    config_mpi_fp32["descriptor"]["precision"] = "float32"
    config_mpi_fp32["fitting_net"]["precision"] = "float32"
    pt2_mpi_fp32_path = os.path.join(base_dir, "deeppot_dpa3_mpi_fp32.pt2")
    print(f"Exporting to {pt2_mpi_fp32_path} ...")  # noqa: T201
    deserialize_to_file(
        pt2_mpi_fp32_path,
        model_record(config_mpi_fp32),
        do_atomic_virial=True,
    )

    write_dpa_reference(pt2_path, "dpa3", __file__)


if __name__ == "__main__":
    main()
