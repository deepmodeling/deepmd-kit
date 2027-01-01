# SPDX-License-Identifier: LGPL-3.0-or-later
"""Source models, named predictions and independent host references."""

from __future__ import (
    annotations,
)

import copy
from typing import (
    TYPE_CHECKING,
)

import numpy as np

from ...data.water import (
    six_atom_inputs,
)
from ...reference.weights import (
    read_weights,
)
from ..expected import (
    atomic_reference,
    check_reference,
    write_expected_ref,
)

if TYPE_CHECKING:
    from collections.abc import (
        Sequence,
    )
    from pathlib import (
        Path,
    )

    from deepmd.deploy.freezer import (
        Artifact,
    )
    from deepmd.execution.bindings.models import (
        BaseModel,
    )
    from deepmd.infer import (
        Session,
    )
    from deepmd.quantities import (
        ModelOutputs,
    )


ENERGY_OUTPUTS = ("energy", "force", "virial", "atom_energy", "atom_virial")


def model_record(config: dict, *, jitter_seed: int | None = None) -> dict:
    """Serialize a model with its original definition for export."""
    from deepmd.execution.bindings.factory import (
        get_model,
    )

    definition = copy.deepcopy(config)
    weights = get_model(definition).serialize()
    if jitter_seed is not None:
        from ...models.dpa4 import (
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
    from deepmd.execution.bindings.models import (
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


def predict(
    session: Session,
    coord: np.ndarray,
    cell: np.ndarray | None,
    types: Sequence[int] | np.ndarray,
    *,
    outputs: tuple[str, ...] = ENERGY_OUTPUTS,
    **conditions: np.ndarray,
) -> ModelOutputs:
    """Evaluate one host frame in its original atom order."""
    from deepmd.structures import (
        AtomicFrames,
    )

    positions = coord.reshape(-1, 3)
    for key in ("spin", "aparam"):
        if key in conditions:
            conditions[key] = conditions[key].reshape(len(positions), -1)
    frames = AtomicFrames(
        positions,
        np.asarray(types),
        cell=None if cell is None else cell.reshape(3, 3),
        pbc=cell is not None,
        conditions=conditions,
    )
    if "spin" in conditions:
        outputs = (*outputs, "force_mag")
    return session.predict(frames, outputs=outputs)


def write_dpa_reference(archive: Path, model: str, source_script: str) -> None:
    """Compare both boundaries against the independent energy, force and virial."""
    from deepmd.infer import (
        open_session,
    )

    coord, box, atype = six_atom_inputs()
    sections = {}
    with open_session(archive) as session:
        for section, cell in (("pbc", box), ("nopbc", None)):
            values = predict(session, coord, cell, atype)
            check_reference(
                model,
                section,
                **{key: values[key] for key in ("energy", "force", "virial")},
            )
            sections[section] = atomic_reference(values)

    write_expected_ref(archive.with_suffix(".expected"), sections, source_script)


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
