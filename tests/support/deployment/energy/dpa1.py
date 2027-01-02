#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Exercise attention and compare bounded and full DPA1 neighborhoods."""

import copy
from pathlib import (
    Path,
)
from tempfile import (
    TemporaryDirectory,
)

import numpy as np

from tests.cases.data.water import (
    six_atom_inputs,
)
from tests.cases.model_inputs.dpa1 import (
    DPA1_CONFIG,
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


def dpa1_data(*, attn_layer: int, numb_aparam: int = 0) -> dict:
    """Build the common DPA1 weights for native and pair-exclusion tests."""
    config = copy.deepcopy(DPA1_CONFIG)
    config["descriptor"]["attn_layer"] = attn_layer
    if numb_aparam:
        config["fitting_net"]["numb_aparam"] = numb_aparam
    return model_record(config)


def _write_reference(reference: Path, comparison: Path, width: int) -> None:
    """Check the paired programs and record the bounded atomic outputs."""
    from deepmd.infer import (
        open_session,
    )

    coord, box, atype = six_atom_inputs()
    conditions = {}
    if width:
        conditions["aparam"] = (np.arange(1, len(atype) * width + 1) * 0.1).reshape(
            -1, width
        )
    sections = {}
    with open_session(reference) as bounded, open_session(comparison) as full:
        for label, cell in (("pbc", box), ("nopbc", None)):
            expected = predict(bounded, coord, cell, atype, **conditions)
            actual = predict(full, coord, cell, atype, **conditions)
            for key, target in expected.items():
                np.testing.assert_allclose(
                    actual[key],
                    target,
                    rtol=0,
                    atol=1e-5,
                    equal_nan=False,
                    err_msg=f"{comparison} differs from {reference} for {label}: {key}",
                )
            check_reference(
                "dpa1_graph_aparam" if width else "dpa1_graph",
                label,
                energy=expected["energy"],
                force=expected["force"],
                virial=expected["virial"],
                atomic_energy=expected["atom_energy"],
                atomic_virial=expected["atom_virial"],
            )
            if width and cell is not None:
                swapped = predict(
                    bounded,
                    coord,
                    cell,
                    atype,
                    aparam=conditions["aparam"][:, ::-1].copy(),
                )
                delta = abs((swapped["energy"] - expected["energy"]).item())
                if not np.isfinite(delta) or delta < 1e-10:
                    raise RuntimeError(
                        "Swapping aparam columns must change the energy."
                    )
            sections[label] = atomic_reference(expected)

    write_expected_ref(comparison.with_suffix(".expected"), sections, __file__)


def main() -> None:
    from deepmd.deploy import (
        freeze,
    )

    base_dir = model_dir(create=True)
    archive = base_dir / "deeppot_dpa1.pt2"
    # Vacant slots participate in the attention normalization.
    freeze(source_model(dpa1_data(attn_layer=2), bounded=True), archive)
    write_dpa_reference(archive, "dpa1", __file__)

    # Below the cap both neighborhoods must include the same physical pairs.
    with TemporaryDirectory(dir=base_dir) as scratch:
        for stem, width, reference in (
            ("deeppot_dpa1_graph", 0, base_dir / "deeppot_dpa1_graph_bounded_ref.pt2"),
            ("deeppot_dpa1_graph_aparam", 2, Path(scratch) / "bounded.pt2"),
        ):
            data = dpa1_data(attn_layer=0, numb_aparam=width)
            comparison = base_dir / f"{stem}.pt2"
            freeze(source_model(data, bounded=False), comparison)
            freeze(source_model(data, bounded=True), reference)
            _write_reference(reference, comparison, width)


if __name__ == "__main__":
    main()
