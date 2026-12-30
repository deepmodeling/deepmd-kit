#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare full and bounded DPA2 graphs and exercise three-body initialization."""

import copy
import os
from typing import (
    TYPE_CHECKING,
)

import numpy as np
from gen_common import (
    check_reference,
    model_record,
    prepare_runtime,
    six_atom_inputs,
    write_dpa_reference,
    write_expected_ref,
)

if TYPE_CHECKING:
    from deepmd.infer import (
        DeepPot,
    )


def _eval_bounded_reference(
    dp: "DeepPot", coord: np.ndarray, box: np.ndarray | None, atype: list[int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read site energies from an archive exported without atomic virials."""
    natoms = len(atype)
    coord = np.asarray(coord).reshape(-1, natoms, 3)
    box = None if box is None else np.asarray(box).reshape(-1, 9)
    output = dp.deep_eval.eval(coord, box, atype, atomic=True)
    return (
        output["energy_redu"].reshape(-1, 1),
        output["energy_derv_r"].reshape(-1, natoms, 3),
        output["energy_derv_c_redu"].reshape(-1, 9),
        output["energy"].reshape(-1, natoms, 1),
    )


def _export_bounded_reference(path: str, data: dict) -> None:
    """Export the single-rank oracle without unused per-atom virial backward passes."""
    from deepmd.pt_expt.export.serialization import (
        deserialize_to_file,
    )

    deserialize_to_file(
        path,
        {**copy.deepcopy(data), "bounded_neighbors": True},
        do_atomic_virial=False,
        with_comm=False,
    )


def main() -> None:
    prepare_runtime()

    from deepmd.infer import (
        DeepPot,
    )
    from deepmd.pt_expt.export.serialization import (
        deserialize_to_file,
    )

    config = {
        "type_map": ["O", "H"],
        "descriptor": {
            "type": "dpa2",
            "repinit": {
                "rcut": 6.0,
                "rcut_smth": 2.0,
                "nsel": 30,
                "neuron": [2, 4, 8],
                "axis_neuron": 4,
                "tebd_dim": 8,
                "tebd_input_mode": "concat",
                "set_davg_zero": True,
                "type_one_side": True,
                "use_three_body": True,
                "three_body_neuron": [2, 4],
                "three_body_sel": 20,
                "three_body_rcut": 4.0,
                "three_body_rcut_smth": 0.5,
            },
            "repformer": {
                "rcut": 3.0,
                "rcut_smth": 1.5,
                "nsel": 15,
                "nlayers": 2,
                "g1_dim": 8,
                "g2_dim": 5,
                "axis_neuron": 4,
                "update_g1_has_conv": True,
                "update_g1_has_drrd": True,
                "update_g1_has_grrg": True,
                "update_g2_has_attn": True,
                "attn1_hidden": 8,
                "attn1_nhead": 2,
                "attn2_hidden": 5,
                "attn2_nhead": 1,
                "update_style": "res_avg",
                "set_davg_zero": True,
            },
            "concat_output_tebd": True,
            "precision": "float64",
            "seed": 1,
        },
        "fitting_net": {
            "neuron": [5, 5, 5],
            "resnet_dt": True,
            "seed": 1,
        },
    }

    base_dir = os.path.dirname(__file__)
    pt2_path = os.path.join(base_dir, "deeppot_dpa2.pt2")
    data = {**model_record(config), "bounded_neighbors": True}
    deserialize_to_file(pt2_path, data, do_atomic_virial=True)
    write_dpa_reference(pt2_path, "dpa2")
    coord, box, atype = six_atom_inputs()

    # LeakSanitizer conflicts with the allocator of the AOTInductor
    # RepFormer backward on full graphs. The sanitizer can clear LD_PRELOAD
    # at startup, so test_cc_local.sh also records the active runtime.
    if (
        os.environ.get("DP_GEN_UNDER_SANITIZER", "") == "lsan"
        or "lsan" in os.environ.get("LD_PRELOAD", "").lower()
    ):
        # The C++ tests discover optional artifacts by filename. Exclude
        # leftovers from a non-sanitized build in a reused workspace.
        for name in (
            "deeppot_dpa2_graph_bounded_ref.pt2",
            "deeppot_dpa2_graph.pt2",
            "deeppot_dpa2_graph.expected",
            "deeppot_dpa2_graph_aparam.pt2",
        ):
            stale = os.path.join(base_dir, name)
            if os.path.exists(stale):
                os.remove(stale)
        print(  # noqa: T201
            "\n// Skipping DPA2 graph section under LeakSanitizer "
            "(AOTInductor .pt2 backward is incompatible with the LSAN runtime; "
            "covered by the non-memleak C++/LAMMPS matrix)."
        )
        return

    graph_config = copy.deepcopy(config)
    graph_config["descriptor"]["repinit"]["use_three_body"] = False

    data = {**model_record(graph_config), "bounded_neighbors": False}
    bounded_path = os.path.join(base_dir, "deeppot_dpa2_graph_bounded_ref.pt2")
    graph_path = os.path.join(base_dir, "deeppot_dpa2_graph.pt2")
    _export_bounded_reference(bounded_path, data)
    deserialize_to_file(graph_path, data, do_atomic_virial=True)

    # Neither graph truncates these neighborhoods. Multi-hop messages can
    # partition the total virial differently, so each deployment retains
    # the atomic contributions of its own program.
    sections = {}
    with DeepPot(bounded_path) as bounded, DeepPot(graph_path) as full:
        for label, cell in (("pbc", box), ("nopbc", None)):
            expected = _eval_bounded_reference(bounded, coord, cell, atype)
            e, f, v, ae = expected
            check_reference(
                "dpa2_graph", label, energy=e, force=f, virial=v, atomic_energy=ae
            )
            if not np.all(np.isfinite(f)) or np.max(np.abs(f)) < 1e-10:
                raise RuntimeError(f"Degenerate bounded DPA2 forces ({label}).")
            actual = full.eval(coord, cell, atype, atomic=True)
            for value, target in zip(actual[:4], expected, strict=True):
                np.testing.assert_allclose(
                    value,
                    target,
                    atol=1e-8,
                    rtol=0,
                    equal_nan=False,
                    err_msg=f"DPA2 full and bounded graphs differ for {label}",
                )
            _, force, _, atom_energy, atom_virial = actual
            sections[label] = {
                "expected_e": atom_energy[0, :, 0],
                "expected_f": force[0],
                "expected_v": atom_virial[0],
            }
    write_expected_ref(
        os.path.join(base_dir, "deeppot_dpa2_graph.expected"),
        sections,
        source_script="source/tests/infer/gen_dpa2.py",
    )

    # A ghost-only rank must still issue every RepFormer exchange in the
    # same order as peers. LAMMPS compares the distributed run with a
    # single-rank evaluation of this atomic-parameter model.
    graph_config["fitting_net"]["numb_aparam"] = 1
    data = {**model_record(graph_config), "bounded_neighbors": False}
    aparam_path = os.path.join(base_dir, "deeppot_dpa2_graph_aparam.pt2")
    deserialize_to_file(aparam_path, data, do_atomic_virial=True)
    with DeepPot(aparam_path) as potential:
        aparam = np.full((1, len(atype), 1), 0.25, dtype=np.float64)
        energy, forces, _ = potential.eval(coord, box, atype, aparam=aparam)
        shifted = potential.eval(coord, box, atype, aparam=aparam + 1.0)[0]
        delta = abs(shifted[0, 0] - energy[0, 0])
        if not np.isfinite(forces).all() or not np.isfinite(delta) or delta <= 1e-12:
            raise RuntimeError(
                "DPA2 has non-finite forces or an invalid atomic parameter response."
            )


if __name__ == "__main__":
    main()
