#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generate DPA1 full and bounded graphs with model-level pair exclusions.

The O-H exclusion leaves O-O and H-H interactions active. The two graphs share
the weights of the unexcluded model used as an energy control.
"""

import numpy as np

from tests.cases.data.water import (
    six_atom_inputs,
)
from tests.cases.reference.inference.values import (
    inference_reference,
)
from tests.support.deployment.artifacts.expected import (
    check_reference,
    write_expected_ref,
)
from tests.support.deployment.artifacts.paths import (
    model_dir,
)
from tests.support.deployment.artifacts.predictions import (
    predict,
)
from tests.support.deployment.artifacts.source import (
    source_model,
)
from tests.support.deployment.energy.dpa1 import (
    dpa1_data,
)


def main() -> None:
    from deepmd.deploy import (
        freeze,
    )
    from deepmd.infer import (
        open_session,
    )

    directory = model_dir(create=True)
    data = dpa1_data(attn_layer=0)
    coord, box, atype = six_atom_inputs()
    with open_session(source_model(data, bounded=False)) as baseline:
        e_none = predict(baseline, coord, box, atype)["energy"].item()

    data["model"]["pair_exclude_types"] = [[0, 1]]
    data["model_def_script"]["pair_exclude_types"] = [[0, 1]]
    for tag, bounded in (("graph", False), ("bounded", True)):
        target = directory / f"deeppot_dpa1_pairexcl_{tag}.pt2"
        freeze(source_model(data, bounded=bounded), target)
        with open_session(target) as session:
            for label, cell in (("pbc", box), ("nopbc", None)):
                values = predict(session, coord, cell, atype)
                check_reference(
                    "dpa1_pairexcl",
                    label,
                    energy=values["energy"],
                    force=values["force"],
                    virial=values["virial"],
                )
                if cell is not None:
                    delta = abs(values["energy"].item() - e_none)
                    assert np.isfinite(delta) and delta >= 1e-6, (
                        f"Invalid {tag} pair exclusion energy delta {delta:.2e}."
                    )

    reference = inference_reference()["dpa1_pairexcl"]["pbc"]
    write_expected_ref(
        directory / "deeppot_dpa1_pairexcl_graph.expected",
        {"pbc": {key: np.asarray(value) for key, value in reference.items()}},
        source_script=__file__,
    )


if __name__ == "__main__":
    main()
