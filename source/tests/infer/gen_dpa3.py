#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Export DPA3 fixtures for single-rank and multi-rank inference."""

import copy
import os

from gen_common import (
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

    from deepmd.pt_expt.export.serialization import (
        deserialize_to_file,
    )

    base_dir = os.path.dirname(__file__)
    config = dpa3_config()

    pt2_path = os.path.join(base_dir, "deeppot_dpa3.pt2")
    print(f"Exporting to {pt2_path} ...")  # noqa: T201
    deserialize_to_file(
        pt2_path, model_record(config), do_atomic_virial=True, lower_kind="nlist"
    )

    # Multi-rank LAMMPS variant (use_loc_mapping=False) — produces a
    # dual-artifact .pt2 with the with-comm AOTI module nested inside
    # so the C++ DeepPotPTExpt routes to it under mpirun.  See
    # source/lmp/tests/test_lammps_dpa3_pt2.py::test_pair_deepmd_mpi_dpa3.
    config_mpi = copy.deepcopy(config)
    config_mpi["descriptor"]["use_loc_mapping"] = False
    pt2_mpi_path = os.path.join(base_dir, "deeppot_dpa3_mpi.pt2")
    print(f"Exporting to {pt2_mpi_path} ...")  # noqa: T201
    deserialize_to_file(pt2_mpi_path, model_record(config_mpi), do_atomic_virial=True)

    # Multi-rank variant WITH model-level ``pair_exclude_types`` — derived
    # CHEAPLY from ``deeppot_dpa3_mpi.pt2`` by patching the exclusion list into
    # the archive, with NO second inductor compile (same weights + lower_kind,
    # only the exclusion list differs).  ``deeppot_dpa3_mpi.pt2`` is the exact
    # no-exclusion baseline.  See ``derive_pair_exclude_pt2`` for why this is
    # sound, and test_lammps_dpa3_pt2.py::test_pair_deepmd_mpi_dpa3_pairexcl_*.
    pt2_pairexcl_mpi_path = os.path.join(base_dir, "deeppot_dpa3_pairexcl_mpi.pt2")
    print(  # noqa: T201
        f"Deriving {pt2_pairexcl_mpi_path} from {pt2_mpi_path} "
        "(pair_exclude_types patch, no recompile) ..."
    )
    derive_pair_exclude_pt2(pt2_mpi_path, pt2_pairexcl_mpi_path, [[0, 1]])

    # Float32 multi-rank variant — same architecture as the float64
    # MPI fixture but with ``precision: float32``.  Used by
    # source/lmp/tests/test_lammps_dpa3_pt2_fp32.py to validate that
    # the comm_dict path (border_op + register_fake/register_autograd)
    # is dtype-agnostic in practice, not just by inspection.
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

    write_dpa_reference(pt2_path, "dpa3")


if __name__ == "__main__":
    main()
