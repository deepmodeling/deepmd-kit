#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare full and bounded DPA2 graphs and exercise three-body initialization."""

import argparse
import copy
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
)

import numpy as np

from ...data.water import (
    six_atom_inputs,
)
from ...paths import (
    model_dir,
)
from ..expected import (
    atomic_reference,
    check_reference,
    write_expected_ref,
)
from .gen_common import (
    model_record,
    prepare_runtime,
    under_lsan,
    write_dpa_reference,
)

if TYPE_CHECKING:
    from deepmd.infer import (
        DeepPot,
    )


def _eval_bounded_reference(
    dp: "DeepPot", coord: np.ndarray, box: np.ndarray | None, atype: list[int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read site energies from an archive exported without atomic virials."""
    output = dp.predict(
        coord, box, atype, output=("energy", "force", "virial", "atom_energy")
    )
    return output["energy"], output["force"], output["virial"], output["atom_energy"]


def _export_bounded_reference(path: str, data: dict) -> None:
    """Export the single-rank oracle without unused per-atom virial backward passes."""
    from deepmd.export.serialization import (
        export_model_record,
    )

    export_model_record(
        path,
        {**copy.deepcopy(data), "bounded_neighbors": True},
        do_atomic_virial=False,
        with_comm=False,
    )


def main(*, base_only: bool = False) -> None:
    if not base_only and under_lsan():
        raise RuntimeError("DPA2 graph export is incompatible with LeakSanitizer.")
    prepare_runtime()

    from deepmd.export.serialization import (
        export_model_record,
    )
    from deepmd.infer import (
        DeepPot,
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

    base_dir = model_dir(create=True)
    pt2_path = str(base_dir / "deeppot_dpa2.pt2")
    data = {**model_record(config), "bounded_neighbors": True}
    export_model_record(pt2_path, data, do_atomic_virial=True)
    write_dpa_reference(pt2_path, "dpa2", __file__)
    if base_only:
        return

    coord, box, atype = six_atom_inputs()
    graph_config = copy.deepcopy(config)
    graph_config["descriptor"]["repinit"]["use_three_body"] = False

    data = {**model_record(graph_config), "bounded_neighbors": False}
    bounded_path = str(base_dir / "deeppot_dpa2_graph_bounded_ref.pt2")
    graph_path = str(base_dir / "deeppot_dpa2_graph.pt2")
    _export_bounded_reference(bounded_path, data)
    export_model_record(graph_path, data, do_atomic_virial=True)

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
            sections[label] = atomic_reference(atom_energy, force, atom_virial)
    write_expected_ref(
        Path(graph_path).with_suffix(".expected"),
        sections,
        source_script=__file__,
    )

    # A ghost-only rank must still issue every RepFormer exchange in the
    # same order as peers. LAMMPS compares the distributed run with a
    # single-rank evaluation of this atomic-parameter model.
    graph_config["fitting_net"]["numb_aparam"] = 1
    data = {**model_record(graph_config), "bounded_neighbors": False}
    aparam_path = str(base_dir / "deeppot_dpa2_graph_aparam.pt2")
    export_model_record(aparam_path, data, do_atomic_virial=True)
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-only", action="store_true")
    main(base_only=parser.parse_args().base_only)
