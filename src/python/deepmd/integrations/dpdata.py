# SPDX-License-Identifier: LGPL-3.0-or-later
"""dpdata driver."""

# Derived from https://github.com/deepmodeling/dpdata/blob/18a0ed5ebced8b1f6887038883d46f31ae9990a4/dpdata/plugins/deepmd.py#L361-L443
# under LGPL-3.0-or-later license.
from typing import (
    TYPE_CHECKING,
)

import dpdata
from dpdata.utils import (
    sort_atom_names,
)

if TYPE_CHECKING:
    from pathlib import (
        Path,
    )

    from deepmd.infer import (
        DeepPot,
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

        self.dp = dp if isinstance(dp, DeepPot) else DeepPot(dp)

    def label(self, data: dict) -> dict:
        """Predict energies, forces and virials in the system's original order.

        Only the model input uses remapped atom types. The returned system
        keeps the caller's type map, frame order and atomic indices.
        """
        nframes, natoms = data["coords"].shape[:2]
        model_types = sort_atom_names(data.copy(), type_map=self.dp.get_type_map())
        outputs = self.dp.predict(
            coords=data["coords"],
            cells=None if data.get("nopbc", False) else data["cells"],
            atom_types=model_types["atom_types"],
        )
        return {
            **data,
            "energies": outputs["energy"].reshape(nframes),
            "forces": outputs["force"].reshape(nframes, natoms, 3),
            "virials": outputs["virial"].reshape(nframes, 3, 3),
        }
