# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bind source definitions, weights and neighbor policies before freezing."""

from __future__ import (
    annotations,
)

import copy
from typing import (
    TYPE_CHECKING,
)

import numpy as np

from tests.cases.reference.inference.weights import (
    read_weights,
)

if TYPE_CHECKING:
    from pathlib import (
        Path,
    )

    from deepmd.deploy.freezer import (
        Artifact,
    )
    from deepmd.dpmodel.composition.evaluation.selection import (
        BaseModel,
    )


def model_record(config: dict, *, jitter_seed: int | None = None) -> dict:
    """Serialize a model with its original definition for export."""
    from deepmd.dpmodel import (
        build,
    )

    definition = copy.deepcopy(config)
    weights = build(definition).serialize()
    if jitter_seed is not None:
        from tests.cases.model_inputs.dpa4 import (
            jitter_zero_arrays,
        )

        # Only the learned child has residual projections. The analytical
        # interaction and the combination layer retain their original biases.
        rng = np.random.default_rng(jitter_seed)
        if definition.get("bridging_method"):
            weights["models"][0] = jitter_zero_arrays(weights["models"][0], rng)
        else:
            weights = jitter_zero_arrays(weights, rng)
    return {"model": weights, "model_def_script": definition}


def source_model(record: dict, *, bounded: bool | None = None) -> BaseModel:
    """Bind weights and the source neighbor policy before freezing."""
    from deepmd.dpmodel.composition.evaluation.selection import (
        BaseModel,
    )

    model = BaseModel.deserialize(copy.deepcopy(record["model"])).eval()
    model.restore_neighborhood(
        record.get("bounded_neighbors") if bounded is None else bounded
    )
    model.definition = record["model_def_script"]
    return model


def export_fixture(source: Path, target: str | Path) -> None:
    """Freeze a reference fixture with the production deployment writer."""
    from deepmd.deploy import (
        freeze,
    )

    freeze(source_model(read_weights(source)), target)


def require_domain(artifact: Artifact) -> None:
    """Require declared domain programs for both open and periodic tests."""
    boundaries = {
        entry.boundary
        for entry in artifact.info.entries
        if entry.layout == "domain" and entry.exchange
    }
    if boundaries != {"open", "periodic"}:
        raise ValueError(
            f"Missing domain programs for {artifact.path}: got {boundaries}"
        )
