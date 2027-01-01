# SPDX-License-Identifier: LGPL-3.0-or-later
"""One-frame predictions in the original host order."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

import numpy as np

from tests.cases.data.water import (
    six_atom_inputs,
)
from tests.support.deployment.artifacts.expected import (
    atomic_reference,
    check_reference,
    write_expected_ref,
)
from tests.support.deployment.artifacts.responses import (
    ENERGY_OUTPUTS,
)

if TYPE_CHECKING:
    from collections.abc import (
        Sequence,
    )
    from pathlib import (
        Path,
    )

    from deepmd.atomistic.quantities import (
        ModelOutputs,
    )
    from deepmd.infer import (
        Session,
    )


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
    from deepmd.atomistic.frames import (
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
