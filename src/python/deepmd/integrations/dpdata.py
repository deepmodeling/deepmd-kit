# SPDX-License-Identifier: LGPL-3.0-or-later
"""dpdata driver."""

# Derived from https://github.com/deepmodeling/dpdata/blob/18a0ed5ebced8b1f6887038883d46f31ae9990a4/dpdata/plugins/deepmd.py#L361-L443
# under LGPL-3.0-or-later license.
from contextlib import (
    ExitStack,
)
from typing import (
    TYPE_CHECKING,
)

import dpdata
import numpy as np

if TYPE_CHECKING:
    from pathlib import (
        Path,
    )

    from deepmd.infer import (
        DeepPot,
    )


_REQUIRED_OUTPUTS = ("energy", "force", "virial")
_UNSUPPORTED_INPUTS = (
    "real_atom_types",
    "charge_spin",
    "fparam",
    "aparam",
    "spin",
    "spins",
)


@dpdata.driver.Driver.register("dp")
@dpdata.driver.Driver.register("deepmd")
@dpdata.driver.Driver.register("deepmd-kit")
class DPDriver(dpdata.driver.Driver):
    """DeePMD-kit driver.

    Parameters
    ----------
    dp : deepmd.infer.DeepPot, str or Path
        An existing predictor, registered model name or model path.

    Examples
    --------
    >>> DPDriver("model.pt2")
    """

    def __init__(self, dp: "DeepPot | str | Path") -> None:
        from deepmd.infer import (
            DeepPot,
        )

        with ExitStack() as cleanup:
            potential = (
                dp if isinstance(dp, DeepPot) else cleanup.enter_context(DeepPot(dp))
            )
            potential.require_outputs(_REQUIRED_OUTPUTS)
            cleanup.pop_all()
        self.dp = potential

    def label(self, data: dict) -> dict:
        """Predict energies, forces and virials in the system's original order.

        Only the model input uses remapped atom types. The returned system
        keeps the caller's type map, frame order and atomic indices.

        Raises
        ------
        ValueError
            If the system supplies frame-dependent types or physical conditions
            that the geometry-only driver cannot represent, or an atom type
            cannot be mapped to the model.
        """
        from deepmd.data.fields import (
            type_remap,
        )

        for name in _UNSUPPORTED_INPUTS:
            if data.get(name) is not None:
                raise ValueError(
                    "The dpdata driver requires fixed atom types and geometry only. "
                    f"Use DeepPot.predict for systems with {name}."
                )
        nframes, natoms = data["coords"].shape[:2]
        names = data["atom_names"]
        types = np.asarray(data["atom_types"])
        if (
            types.shape != (natoms,)
            or types.dtype.kind not in "iu"
            or (types.size and (types.min() < 0 or types.max() >= len(names)))
        ):
            raise ValueError(
                f"Expected {natoms} fixed atom type indices in [0, {len(names)})."
            )
        # A system can list unused elements. Only occupied types need model rows.
        remap = type_remap(names, self.dp.get_type_map())
        if remap is not None:
            indices = remap[types]
            if indices.size and indices.min() < 0:
                missing = names[types[indices.argmin()]]
                raise ValueError(f"Atom type {missing!r} is absent from the model.")
            types = indices
        outputs = self.dp.predict(
            coords=data["coords"],
            cells=None if data.get("nopbc", False) else data["cells"],
            atom_types=types,
            output=_REQUIRED_OUTPUTS,
        )
        return {
            **data,
            "energies": outputs["energy"].reshape(nframes),
            "forces": outputs["force"].reshape(nframes, natoms, 3),
            "virials": outputs["virial"].reshape(nframes, 3, 3),
        }
