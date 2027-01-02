#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare full and bounded DPA2 graphs and exercise three-body initialization."""

import argparse

import numpy as np

from tests.cases.data.water import (
    six_atom_inputs,
)
from tests.support.deployment.artifacts.expected import (
    atomic_reference,
    check_reference,
    write_expected_ref,
)
from tests.support.deployment.artifacts.paths import (
    model_dir,
)
from tests.support.deployment.artifacts.predictions import (
    predict,
    write_dpa_reference,
)
from tests.support.deployment.artifacts.source import (
    model_record,
    source_model,
)


def main(task: str) -> None:
    from deepmd.deploy import (
        freeze,
    )
    from deepmd.infer import (
        open_session,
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
                "use_three_body": task == "three-body",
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
    if task == "three-body":
        archive = base_dir / "deeppot_dpa2.pt2"
        freeze(source_model(model_record(config), bounded=True), archive)
        write_dpa_reference(archive, "dpa2", __file__)
        return

    coord, box, atype = six_atom_inputs()
    data = model_record(config)
    bounded_path = base_dir / "deeppot_dpa2_graph_bounded_ref.pt2"
    graph_path = base_dir / "deeppot_dpa2_graph.pt2"
    freeze(source_model(data, bounded=True), bounded_path)
    freeze(source_model(data, bounded=False), graph_path)

    # Multi-hop messages can partition the virial differently between atoms.
    sections = {}
    keys = ("energy", "force", "virial", "atom_energy")
    with open_session(bounded_path) as bounded, open_session(graph_path) as full:
        for label, cell in (("pbc", box), ("nopbc", None)):
            expected = predict(bounded, coord, cell, atype, outputs=keys)
            check_reference(
                "dpa2_graph",
                label,
                energy=expected["energy"],
                force=expected["force"],
                virial=expected["virial"],
                atomic_energy=expected["atom_energy"],
            )
            actual = predict(full, coord, cell, atype)
            for key in keys:
                np.testing.assert_allclose(
                    actual[key],
                    expected[key],
                    atol=1e-8,
                    rtol=0,
                    equal_nan=False,
                    err_msg=f"DPA2 full and bounded graphs differ for {label}: {key}",
                )
            sections[label] = atomic_reference(actual)
    write_expected_ref(graph_path.with_suffix(".expected"), sections, __file__)

    config["fitting_net"]["numb_aparam"] = 1
    aparam_path = base_dir / "deeppot_dpa2_graph_aparam.pt2"
    freeze(source_model(model_record(config), bounded=False), aparam_path)
    with open_session(aparam_path) as session:
        aparam = np.full((len(atype), 1), 0.25, dtype=np.float64)
        original = predict(session, coord, box, atype, aparam=aparam)
        shifted = predict(session, coord, box, atype, aparam=aparam + 1.0)
        delta = abs((shifted["energy"] - original["energy"]).item())
        if (
            not np.isfinite(original["force"]).all()
            or not np.isfinite(delta)
            or delta <= 1e-12
        ):
            raise RuntimeError("Invalid DPA2 forces or atomic parameter response.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("three-body", "graph"), required=True)
    main(parser.parse_args().task)
