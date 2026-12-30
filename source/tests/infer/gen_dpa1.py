#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Exercise attention and compare bounded and full DPA1 neighborhoods."""

import copy
import os

import numpy as np
from gen_common import (
    check_reference,
    model_record,
    prepare_runtime,
    six_atom_inputs,
    write_dpa_reference,
    write_expected_ref,
)


def dpa1_data(*, attn_layer: int, numb_aparam: int = 0) -> dict:
    """Build the common DPA1 weights for native and pair-exclusion tests."""
    config = {
        "type_map": ["O", "H"],
        "descriptor": {
            "type": "se_atten",
            "sel": 30,
            "rcut_smth": 2.0,
            "rcut": 6.0,
            "neuron": [2, 4, 8],
            "axis_neuron": 4,
            "attn": 5,
            "attn_layer": attn_layer,
            "attn_dotr": True,
            "attn_mask": False,
            "activation_function": "tanh",
            "scaling_factor": 1.0,
            "normalize": True,
            "temperature": 1.0,
            "type_one_side": True,
            "seed": 1,
        },
        "fitting_net": {
            "neuron": [5, 5, 5],
            "resnet_dt": True,
            "seed": 1,
        },
    }
    if numb_aparam:
        config["fitting_net"]["numb_aparam"] = numb_aparam
    return model_record(config)


def _write_reference(prefix: str, reference: str, comparison: str, width: int) -> None:
    """Check the paired programs and record the bounded atomic outputs."""
    from deepmd.infer import (
        DeepPot,
    )

    coord, box, atype = six_atom_inputs()
    dp = DeepPot(reference)
    other = DeepPot(comparison)

    # The C++ fixture supplies two different components per atom.
    # Swapping them must affect the energy to detect column broadcasts.
    aparam = None
    if width:
        aparam = (np.arange(1, len(atype) * width + 1) * 0.1).reshape(1, -1, width)
    sections = {}
    for label, cell in (("pbc", box), ("nopbc", None)):
        expected = dp.eval(coord, cell, atype, atomic=True, aparam=aparam)
        actual = other.eval(coord, cell, atype, atomic=True, aparam=aparam)
        for value, target in zip(actual, expected, strict=True):
            np.testing.assert_allclose(
                value,
                target,
                rtol=0,
                atol=1e-5,
                equal_nan=False,
                err_msg=f"{comparison} differs from {reference} for {label}",
            )
        energy, force, virial, atom_energy, atom_virial = expected
        check_reference(
            "dpa1_graph_aparam" if width else "dpa1_graph",
            label,
            energy=energy,
            force=force,
            virial=virial,
            atomic_energy=atom_energy,
            atomic_virial=atom_virial,
        )
        if not np.all(np.isfinite(force)) or np.max(np.abs(force)) < 1e-10:
            raise RuntimeError(f"Degenerate forces for {reference} ({label}).")
        if aparam is not None and cell is not None:
            swapped = dp.eval(coord, cell, atype, aparam=aparam[..., ::-1].copy())[0]
            delta = abs(swapped[0, 0] - energy[0, 0])
            if not np.isfinite(delta) or delta < 1e-10:
                raise RuntimeError("Swapping aparam columns must change the energy.")
        sections[label] = {
            "expected_e": atom_energy[0, :, 0],
            "expected_f": force[0],
            "expected_v": atom_virial[0],
        }

    write_expected_ref(
        prefix + ".expected",
        sections=sections,
        source_script="source/tests/infer/gen_dpa1.py",
    )


def main() -> None:
    prepare_runtime()

    from deepmd.pt_expt.export.serialization import (
        deserialize_to_file,
    )

    base_dir = os.path.dirname(__file__)
    archive = os.path.join(base_dir, "deeppot_dpa1.pt2")
    # Vacant slots participate in the attention normalization.
    data = {**dpa1_data(attn_layer=2), "bounded_neighbors": True}
    deserialize_to_file(archive, data, do_atomic_virial=True)
    write_dpa_reference(archive, "dpa1")

    # The attention-free model sums the same physical pairs in both
    # neighborhoods when the number of neighbors stays below the limit.
    for stem, width in (("deeppot_dpa1_graph", 0), ("deeppot_dpa1_graph_aparam", 2)):
        data = dpa1_data(attn_layer=0, numb_aparam=width)
        prefix = os.path.join(base_dir, stem)
        reference = prefix + ("_bounded_ref.pte" if width else "_bounded_ref.pt2")
        comparison = prefix + ".pt2"
        deserialize_to_file(
            comparison,
            {**copy.deepcopy(data), "bounded_neighbors": False},
            do_atomic_virial=True,
        )
        deserialize_to_file(
            reference, {**data, "bounded_neighbors": True}, do_atomic_virial=True
        )
        _write_reference(prefix, reference, comparison, width)


if __name__ == "__main__":
    main()
