# SPDX-License-Identifier: LGPL-3.0-or-later
"""Small water models with device-independent architecture and precision."""

import copy

from tests.cases.model_inputs.dpa1 import (
    SMALL_DPA1_CONFIG,
)
from tests.cases.model_inputs.dpa2 import (
    DPA2_CONFIG,
)
from tests.cases.model_inputs.dpa3 import (
    EXCHANGE_CONFIG,
)
from tests.cases.model_inputs.dpa4 import (
    dpa4_model_config,
)
from tests.cases.model_inputs.dpa4c import (
    water_model,
)
from tests.cases.model_inputs.se_a import (
    model_se_e2_a,
)


def _config(kind: str) -> dict:
    if kind == "dpa4c":
        return water_model()
    if kind == "dpa4":
        config = dpa4_model_config()
        config["descriptor"].update(channels=4, n_radial=3, lmax=1, n_blocks=1)
        config["fitting_net"]["neuron"] = [8]
    else:
        config = copy.deepcopy(
            {
                "dpa1": SMALL_DPA1_CONFIG,
                "dpa2": DPA2_CONFIG,
                "dpa3": EXCHANGE_CONFIG,
                "se_e2_a": model_se_e2_a,
            }[kind]
        )
    config["type_map"] = ["O", "H"]
    if kind == "se_e2_a":
        config["descriptor"]["sel"] = config["descriptor"]["sel"][:2]
    return config
