# SPDX-License-Identifier: LGPL-3.0-or-later
"""Label fixed-composition dpdata systems in their original atom order."""

# Derived from https://github.com/deepmodeling/dpdata/blob/18a0ed5ebced8b1f6887038883d46f31ae9990a4/dpdata/plugins/deepmd.py#L361-L443
# under LGPL-3.0-or-later license.
from __future__ import (
    annotations,
)

import weakref
from copy import (
    deepcopy,
)
from typing import (
    TYPE_CHECKING,
)

import dpdata
import numpy as np

from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.integrations.potential.outputs import (
    check_potential_outputs,
)

if TYPE_CHECKING:
    from pathlib import (
        Path,
    )

    import torch

    from deepmd.infer import (
        Session,
    )


_LABELS = {"energy": "energies", "force": "forces", "virial": "virials"}
_CONDITIONS = (
    "real_atom_types",
    "charge_spin",
    "charge",
    "multiplicity",
    "fparam",
    "aparam",
    "spin",
    "spins",
    "magnetic_moments",
)


def _geometry(data: dict) -> AtomicFrames:
    nframes, natoms = data["coords"].shape[:2]
    for name in _CONDITIONS:
        value = data.get(name)
        if value is None:
            continue
        if name == "charge":
            # A site charge is a label. A single column per frame can
            # instead specify the electronic state, even for one atom.
            shape = np.shape(value)
            if shape == (nframes, natoms, 1) or (
                natoms > 1 and shape == (nframes, natoms)
            ):
                continue
        raise ValueError(
            "The dpdata driver requires fixed types and geometry only. "
            f"Use session.predict with AtomicFrames for systems with {name}."
        )

    types = np.asarray(data["atom_types"])
    if types.shape != (natoms,) or types.dtype.kind not in "iu" or np.any(types < 0):
        raise ValueError(
            f"Expected {natoms} fixed, nonnegative atom type indices. "
            "Use session.predict with AtomicFrames for variable atom types."
        )
    periodic = not data.get("nopbc", False)
    return AtomicFrames(
        positions=data["coords"],
        atom_types=types,
        type_map=tuple(data["atom_names"]),
        cell=data["cells"] if periodic else None,
        pbc=periodic,
    )


@dpdata.driver.Driver.register("dp")
@dpdata.driver.Driver.register("deepmd")
@dpdata.driver.Driver.register("deepmd-kit")
class DPDriver(dpdata.driver.Driver):
    """Predict frame energies, atomic forces and frame virials for dpdata.

    Parameters
    ----------
    dp : str, Path, torch.nn.Module or Session
        Checkpoint, deployed program, selected model or borrowed session.
        The model must provide all three quantities from geometry and its
        own default conditions.
    task : str, optional
        Task to select when opening a model.
    """

    def __init__(
        self, dp: str | Path | torch.nn.Module | Session, *, task: str | None = None
    ) -> None:
        from deepmd.infer import (
            Session,
            open_session,
        )

        if isinstance(dp, Session):
            if task is not None:
                raise ValueError("A borrowed session already has a selected task.")
            self.session = dp
        else:
            self.session = open_session(dp, task=task)
            # MultiSystems reuses a driver for every system and provides no
            # close callback. The session lifetime follows the driver.
            weakref.finalize(self, self.session.close)

    def label(self, data: dict) -> dict:
        """Return independent labels in eV, eV/Å and eV, respectively.

        The input type map and all atom and frame axes remain unchanged.
        A system with missing predictions cannot be labeled.
        """
        result = self.session.predict(_geometry(data), outputs=tuple(_LABELS))
        check_potential_outputs(result, _LABELS)
        labels = {label: result[name] for name, label in _LABELS.items()}
        structure = deepcopy({k: v for k, v in data.items() if k not in labels})
        return structure | labels
