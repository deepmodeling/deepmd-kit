# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compress a native DPModel file by tabulating embedding networks."""

import logging

from deepmd.dpmodel.compression.domain import (
    resolve_min_nbor_dist,
)
from deepmd.dpmodel.neighbor.update_sel import (
    UpdateSel,
)
from deepmd.dpmodel.serialization import (
    bounded_neighbors,
    deserialize_model,
    load_dp_model,
    save_dp_model,
)

log = logging.getLogger(__name__)


def enable_compression(
    input_file: str,
    output: str,
    stride: float = 0.01,
    extrapolate: int = 5,
    check_frequency: int = -1,
    training_script: str | None = None,
) -> None:
    """Compress a native ``.dp``/``.yaml`` model."""
    record = load_dp_model(input_file)
    model = deserialize_model(record)
    minimum = resolve_min_nbor_dist(model, UpdateSel(), training_script)
    model.min_nbor_dist = minimum
    model.enable_compression(extrapolate, stride, stride * 10, check_frequency)
    # Slot-based tables cannot replace a full-neighborhood calculation.
    if bounded_neighbors(record) is False and not model.atomic_model.uses_graph_lower():
        record["auxiliary_tables"] = True
        log.info("Retaining the full-neighborhood network for prediction.")
    record["model"] = model.serialize()
    if minimum is not None:
        record["min_nbor_dist"] = minimum
    save_dp_model(output, record)
    log.info("Compressed model saved to %s", output)
