# SPDX-License-Identifier: LGPL-3.0-or-later
"""Native-spin SeZM energy model.

The native scheme conditions the descriptor on time-even contractions of
atomic magnetic moments and obtains the magnetic force as the negative spin
gradient of the energy. The neighbor list, type map and selection use the
real-system sizes.
"""

from copy import (
    deepcopy,
)
from typing import (
    Any,
)

import torch
from einops import (
    rearrange,
)

from deepmd.dpmodel import (
    ModelOutputDef,
)
from deepmd.dpmodel.spin import (
    Spin,
)
from deepmd.pt.model.atomic_model.sezm_atomic_model import (
    SeZMAtomicModel,
)
from deepmd.pt.model.model.model import (
    BaseModel,
)
from deepmd.pt.model.model.sezm_model import (
    SeZMModel,
)
from deepmd.pt_expt.runtime.tensor import (
    to_torch_tensor,
)
from deepmd.utils.version import (
    check_version_compatibility,
)


@BaseModel.register("sezm_native_spin")
class SeZMNativeSpinModel(SeZMModel):
    """SeZM energy model with native spin.

    The per-atom spin enters the descriptor through :class:`SpinEmbedding`, and
    the magnetic force is the negative spin gradient of the energy, produced by
    the same backward as the conservative force and virial.

    Parameters
    ----------
    spin
        Spin metadata describing which real atom types carry spin.
    *args
        Positional arguments forwarded to :class:`SeZMModel`.
    **kwargs
        Keyword arguments forwarded to :class:`SeZMModel`.
    """

    model_type = "sezm_native_spin"

    def __init__(
        self,
        *args: Any,
        spin: Spin,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.spin = spin
        self.ntypes_real = self.spin.ntypes_real
        # Per-type 0/1 spin gate.
        self.register_buffer(
            "spin_mask",
            to_torch_tensor(self.spin.get_spin_mask()),
            persistent=False,
        )

    # =========================================================================
    # Forward Methods
    # =========================================================================

    def _make_mask_mag(self, atype: torch.Tensor) -> torch.Tensor:
        """Return the magnetic-type mask without indexing phantom sentinels."""
        safe_atype, real_atom = self._sanitize_atom_types(atype)
        spin_active = self.spin_mask.index_select(
            0,
            safe_atype.reshape(-1),
        ).reshape(*atype.shape, 1)
        return (spin_active > 0.0) & real_atom.unsqueeze(-1)

    def forward(
        self,
        coord: torch.Tensor,
        atype: torch.Tensor,
        spin: torch.Tensor,
        box: torch.Tensor | None = None,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        do_atomic_virial: bool = False,
        charge_spin: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return native-spin SeZM predictions with public output keys.

        ``mask_mag`` is built from the per-type spin gate on the local
        ``atype``; non-magnetic atoms already carry a zero magnetic force (the
        descriptor gates the spin embedding by type), so the force itself needs
        no re-masking. Phantom padding uses a lookup-safe type but is intersected
        with the physical-atom mask, so it always reports ``False``. This is the
        runtime counterpart of the static schema in :meth:`translated_output_def`.
        """
        model_ret = self.forward_common(
            coord,
            atype,
            box,
            fparam=fparam,
            aparam=aparam,
            do_atomic_virial=do_atomic_virial,
            charge_spin=charge_spin,
            spin=spin,
        )
        model_predict: dict[str, torch.Tensor] = {
            "atom_energy": model_ret["energy"],
            "energy": model_ret["energy_redu"],
            "mask_mag": self._make_mask_mag(atype),
        }
        if self.do_grad_r("energy"):
            model_predict["force"] = rearrange(
                model_ret["energy_derv_r"], "nf n 1 three -> nf n three", three=3
            )
            model_predict["force_mag"] = rearrange(
                model_ret["energy_derv_r_mag"], "nf n 1 three -> nf n three", three=3
            )
        if self.do_grad_c("energy"):
            model_predict["virial"] = rearrange(
                model_ret["energy_derv_c_redu"], "nf 1 nine -> nf nine", nine=9
            )
            if do_atomic_virial:
                model_predict["atom_virial"] = rearrange(
                    model_ret["energy_derv_c"], "nf n 1 nine -> nf n nine", nine=9
                )
        if "mask" in model_ret:
            model_predict["mask"] = model_ret["mask"]
        return model_predict

    # =========================================================================
    # Mode Selection
    # =========================================================================

    def set_active_mode(self, mode: str) -> None:
        """Switch mode, allowing only the conservative energy path."""
        normalized = str(mode).lower()
        if normalized != "ener":
            raise NotImplementedError("SeZM native spin supports only the `ener` path.")
        super().set_active_mode(normalized)

    def set_active_mode_from_loss(self, loss_type: str) -> None:
        """Select execution mode from loss type."""
        normalized = str(loss_type).lower()
        if normalized == "dens":
            raise NotImplementedError("SeZM native spin supports only the `ener` path.")
        if normalized in {"ener", "ener_spin"}:
            self.set_active_mode("ener")

    # =========================================================================
    # Output Definitions and Metadata
    # =========================================================================

    def has_spin(self) -> bool:
        """Return whether this model consumes spin input."""
        return True

    def model_output_def(self) -> ModelOutputDef:
        """Return the spin-aware model output definition."""
        atomic_output_def = self.atomic_output_def()
        atomic_output_def["energy"].magnetic = True
        return ModelOutputDef(atomic_output_def)

    def translated_output_def(self) -> dict[str, Any]:
        """Translate internal output definitions to public spin keys."""
        out_def_data = self.model_output_def().get_data()
        output_def = {
            "atom_energy": out_def_data["energy"],
            "energy": out_def_data["energy_redu"],
            "mask_mag": out_def_data["mask_mag"],
        }
        if self.do_grad_r("energy"):
            output_def["force"] = deepcopy(out_def_data["energy_derv_r"])
            output_def["force"].squeeze(-2)
            output_def["force_mag"] = deepcopy(out_def_data["energy_derv_r_mag"])
            output_def["force_mag"].squeeze(-2)
        if self.do_grad_c("energy"):
            output_def["virial"] = deepcopy(out_def_data["energy_derv_c_redu"])
            output_def["virial"].squeeze(-2)
            output_def["atom_virial"] = deepcopy(out_def_data["energy_derv_c"])
            output_def["atom_virial"].squeeze(-2)
        return output_def

    # =========================================================================
    # Serialization
    # =========================================================================

    def serialize(self) -> dict[str, Any]:
        """Serialize the native-spin SeZM model."""
        data = super().serialize()
        data["type"] = self.model_type
        data["spin"] = self.spin.serialize()
        return data

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> "SeZMNativeSpinModel":
        """Deserialize a native-spin SeZM model."""
        data = data.copy()
        version = int(data.pop("@version", 1))
        check_version_compatibility(version, 2, 1)
        data.pop("@class", None)
        data.pop("type", None)
        spin = Spin.deserialize(data.pop("spin"))
        atomic_model = SeZMAtomicModel.deserialize(data.pop("atomic_model"))
        model = cls(atomic_model_=atomic_model, spin=spin, **data)
        model._restore_lora_trainability()
        return model
