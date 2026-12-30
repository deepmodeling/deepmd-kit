# SPDX-License-Identifier: LGPL-3.0-or-later
"""Resolve the tabulation domain for portable and exported models."""

import logging
from typing import (
    TYPE_CHECKING,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.model.base_model import (
        BaseModel,
    )
    from deepmd.dpmodel.neighbor.selection import (
        BaseUpdateSel,
    )

log = logging.getLogger(__name__)


def resolve_min_nbor_dist(
    model: "BaseModel",
    selector: "BaseUpdateSel",
    training_script: str | None,
    *,
    saved: float | None = None,
    recompute: bool = False,
) -> float | None:
    """Measure distances only for tables whose domain depends on training data."""
    minimum = model.get_min_nbor_dist()
    if minimum is None:
        minimum = saved
    if not model.compression_needs_min_nbor_dist():
        if recompute:
            log.warning(
                "--recompute-min-nbor-dist does not apply to this model. "
                "Its tabulation domain is fixed analytically."
            )
        return minimum
    if minimum is not None and not recompute:
        return minimum
    if training_script is None:
        if recompute:
            raise ValueError(
                "Recomputing the minimal neighbor distance requires "
                "the training script and data (via -t, --training-script)."
            )
        raise ValueError(
            "The model does not have a minimum neighbor distance. "
            "Supply training_script, or freeze without --compress and run dp compress with -t INPUT.json."
        )
    log.info("Measuring the minimum neighbor distance from training data.")
    return _measure_min_nbor_dist(training_script, selector)


def _measure_min_nbor_dist(training_script: str, selector: "BaseUpdateSel") -> float:
    from deepmd.common import (
        j_loader,
    )
    from deepmd.config.compat import (
        update_deepmd_input,
    )
    from deepmd.data.system import (
        get_neighbor_stat_data,
    )

    config = update_deepmd_input(j_loader(training_script))
    training = config["training"]
    if "data_dict" in training:
        raise ValueError(
            "Compression requires a single-task training script. Supply the "
            "training data and type map of the exported head."
        )
    data = get_neighbor_stat_data(
        training["training_data"], config["model"].get("type_map")
    )
    return float(selector.get_min_nbor_dist(data))
