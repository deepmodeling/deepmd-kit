# SPDX-License-Identifier: LGPL-3.0-or-later
"""dpdata driver."""

# Derived from https://github.com/deepmodeling/dpdata/blob/18a0ed5ebced8b1f6887038883d46f31ae9990a4/dpdata/plugins/deepmd.py#L361-L443
# under LGPL-3.0-or-later license.
# The original deepmd driver maintained in the dpdata package will be overridden.
# The class in the dpdata package needs to handle different situations for v1 and v2 interface,
# which is too complex with the development of deepmd-kit.
# So, it will be a good idea to ship it with DeePMD-kit itself.
import dpdata
from dpdata.utils import (
    sort_atom_names,
)


@dpdata.driver.Driver.register("dp")
@dpdata.driver.Driver.register("deepmd")
@dpdata.driver.Driver.register("deepmd-kit")
class DPDriver(dpdata.driver.Driver):
    """DeePMD-kit driver.

    Parameters
    ----------
    dp : deepmd.DeepPot or str
        The deepmd-kit potential class or the filename of the model.

    Examples
    --------
    >>> DPDriver("frozen_model.pb")
    """

    def __init__(self, dp: str) -> None:
        from deepmd.infer.deep_pot import (
            DeepPot,
        )

        if not isinstance(dp, DeepPot):
            self.dp = DeepPot(dp, auto_batch_size=True)
        else:
            self.dp = dp

    def label(self, data: dict) -> dict:
        """Label a system data by deepmd-kit. Returns new data with energy, forces, and virials.

        Parameters
        ----------
        data : dict
            System data with coordinates and atom types. Optional ``fparam``,
            ``aparam`` and ``charge_spin`` arrays are read from the dictionary
            when present. Spin models require ``spins`` with shape
            (nframes, natoms, 3).

        Returns
        -------
        dict
            Labeled data with energies, forces and virials. Spin models
            also return magnetic forces in ``force_mags``; non-spin models
            drop any pre-existing ``force_mags`` from the returned copy.
        """
        nframes = data["coords"].shape[0]
        natoms = data["coords"].shape[1]
        type_map = self.dp.get_type_map()
        # important: dpdata type_map may not be the same as the model type_map
        # note: while we want to change the type_map when feeding to DeepPot,
        # we don't want to change the type_map in the returned data
        sorted_data = sort_atom_names(data.copy(), type_map=type_map)
        atype = sorted_data["atom_types"]

        coord = data["coords"].reshape((nframes, natoms * 3))
        # sometimes data["nopbc"] may be False
        if not data.get("nopbc", False):
            cell = data["cells"].reshape((nframes, 9))
        else:
            cell = None
        inputs = {
            key: data[key] for key in ("fparam", "aparam") if data.get(key) is not None
        }
        if data.get("charge_spin") is not None and self.dp.has_chg_spin_ebd():
            inputs["charge_spin"] = data["charge_spin"]
        if self.dp.has_spin:
            if data.get("spins") is None:
                raise ValueError(
                    "A spin model requires per-atom spins in the dpdata system."
                )
            inputs["spin"] = data["spins"]
        outputs = self.dp.eval(coords=coord, cells=cell, atom_types=atype, **inputs)
        e, f, v = outputs[:3]
        data = data.copy()
        data["energies"] = e.reshape((nframes,))
        data["forces"] = f.reshape((nframes, natoms, 3))
        data["virials"] = v.reshape((nframes, 3, 3))
        if self.dp.has_spin:
            data["force_mags"] = outputs[3].reshape((nframes, natoms, 3))
        else:
            # Drop stale magnetic forces copied from an earlier spin-labeled
            # system so non-spin predictions never carry labels from another model.
            data.pop("force_mags", None)
        return data
