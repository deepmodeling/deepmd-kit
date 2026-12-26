# SPDX-License-Identifier: LGPL-3.0-or-later
import types
from typing import (
    Any,
)

import torch
from torch.fx.experimental.proxy_tensor import (
    make_fx,
)

from deepmd.dpmodel.atomic_model import (
    DPPropertyAtomicModel,
)
from deepmd.dpmodel.model.dp_model import (
    DPModelCommon,
)

from .make_model import (
    _pad_nlist_for_export,
    make_model,
)
from .model import (
    BaseModel,
)

DPPropertyModel_ = make_model(DPPropertyAtomicModel, T_Bases=(BaseModel,))


@BaseModel.register("property")
class PropertyModel(DPModelCommon, DPPropertyModel_):
    def __init__(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        DPModelCommon.__init__(self)
        DPPropertyModel_.__init__(self, *args, **kwargs)

    def get_var_name(self) -> str:
        """Get the name of the property."""
        return self.get_fitting_net().var_name

    def get_task_dim(self) -> int:
        """Get the output dimension of the property."""
        return self.get_fitting_net().dim_out

    def get_intensive(self) -> bool:
        """Whether the property is intensive."""
        return self.model_output_def()[self.get_var_name()].intensive

    def _translate_eager_call(
        self,
        model_ret: dict[str, torch.Tensor],
        atype: torch.Tensor,
        do_atomic_virial: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Expose property fields on the input node axis and the frame axis."""
        name = self.get_var_name()
        result = {}
        if name in model_ret:
            result[f"atom_{name}"] = model_ret[name]
        if f"{name}_redu" in model_ret:
            result[name] = model_ret[f"{name}_redu"]
        for key in ("mask", "n_node"):
            if key in model_ret:
                result[key] = model_ret[key]
        return result

    def forward(
        self,
        coord: torch.Tensor,
        atype: torch.Tensor,
        box: torch.Tensor | None = None,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        do_atomic_virial: bool = False,
        charge_spin: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        model_ret = self.call_common(
            coord,
            atype,
            box,
            fparam=fparam,
            aparam=aparam,
            charge_spin=charge_spin,
            do_atomic_virial=do_atomic_virial,
        )
        return self._translate_eager_call(model_ret, atype)

    def forward_ragged(
        self,
        coord: torch.Tensor,
        atype: torch.Tensor,
        n_node: torch.Tensor,
        box: torch.Tensor | None = None,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        do_atomic_virial: bool = False,
        charge_spin: torch.Tensor | None = None,
        spin: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Evaluate frame properties on a flat, frame-major node axis."""
        result = self.call_common_ragged(
            coord,
            atype,
            n_node,
            box,
            fparam=fparam,
            aparam=aparam,
            charge_spin=charge_spin,
            do_atomic_virial=do_atomic_virial,
            spin=spin,
        )
        return self._translate_eager_call(result, atype)

    def forward_lower(
        self,
        extended_coord: torch.Tensor,
        extended_atype: torch.Tensor,
        nlist: torch.Tensor,
        mapping: torch.Tensor | None = None,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        do_atomic_virial: bool = False,
        charge_spin: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        model_ret = self.call_common_lower(
            extended_coord,
            extended_atype,
            nlist,
            mapping,
            fparam=fparam,
            aparam=aparam,
            charge_spin=charge_spin,
            do_atomic_virial=do_atomic_virial,
        )
        return self._translate_eager_call(model_ret, extended_atype)

    def translated_output_def(self) -> dict[str, Any]:
        out_def_data = self.model_output_def().get_data()
        var_name = self.get_var_name()
        output_def = {
            f"atom_{var_name}": out_def_data[var_name],
            var_name: out_def_data[f"{var_name}_redu"],
        }
        if "mask" in out_def_data:
            output_def["mask"] = out_def_data["mask"]
        return output_def

    def forward_lower_exportable(
        self,
        extended_coord: torch.Tensor,
        extended_atype: torch.Tensor,
        nlist: torch.Tensor,
        mapping: torch.Tensor | None = None,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        do_atomic_virial: bool = False,
        charge_spin: torch.Tensor | None = None,
        **make_fx_kwargs: Any,
    ) -> torch.nn.Module:
        model = self

        def fn(
            extended_coord: torch.Tensor,
            extended_atype: torch.Tensor,
            nlist: torch.Tensor,
            mapping: torch.Tensor | None,
            fparam: torch.Tensor | None,
            aparam: torch.Tensor | None,
            charge_spin: torch.Tensor | None,
        ) -> dict[str, torch.Tensor]:
            extended_coord = extended_coord.detach().requires_grad_(True)
            nlist = _pad_nlist_for_export(nlist)
            return model.forward_lower(
                extended_coord,
                extended_atype,
                nlist,
                mapping,
                fparam=fparam,
                aparam=aparam,
                charge_spin=charge_spin,
                do_atomic_virial=do_atomic_virial,
            )

        # See make_model.py for the rationale of the pad + monkeypatch.
        _orig_need_sort = model.need_sorted_nlist_for_lower
        model.need_sorted_nlist_for_lower = types.MethodType(lambda self: True, model)
        try:
            traced = make_fx(fn, **make_fx_kwargs)(
                extended_coord,
                extended_atype,
                nlist,
                mapping,
                fparam,
                aparam,
                charge_spin,
            )
        finally:
            model.need_sorted_nlist_for_lower = _orig_need_sort
        return traced
