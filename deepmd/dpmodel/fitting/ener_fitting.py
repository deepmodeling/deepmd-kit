# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.dpmodel.common import (
    DEFAULT_PRECISION,
)
from deepmd.dpmodel.descriptor.dpa4c_nn.element_experts import (
    ElementExpertUpdate,
    expert_options,
    merged_options,
)
from deepmd.dpmodel.fitting.invar_fitting import (
    InvarFitting,
)
from deepmd.dpmodel.utils.seed import (
    child_seed,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.fitting.general_fitting import (
        GeneralFitting,
    )

from deepmd.utils.version import (
    check_version_compatibility,
)


@InvarFitting.register("ener")
class EnergyFittingNet(InvarFitting):
    # Compose rather than replace the base documentation so AutoAPI/numpydoc
    # retains the fitting equations and complete Parameters section.
    __doc__ = r"""Fit scalar atomic energies :math:`E_i=F_\theta(\mathcal D_i)`.

        """ + (InvarFitting.__doc__ or "")

    def __init__(
        self,
        ntypes: int,
        dim_descrpt: int,
        neuron: list[int] = [120, 120, 120],
        resnet_dt: bool = True,
        numb_fparam: int = 0,
        numb_aparam: int = 0,
        dim_case_embd: int = 0,
        rcond: float | None = None,
        tot_ener_zero: bool = False,
        trainable: list[bool] | None = None,
        atom_ener: list[float] | None = None,
        vacuum_ref: bool = False,
        activation_function: str = "tanh",
        precision: str = DEFAULT_PRECISION,
        layer_name: list[str | None] | None = None,
        use_aparam_as_mask: bool = False,
        spin: Any = None,
        mixed_types: bool = False,
        exclude_types: list[int] = [],
        type_map: list[str] | None = None,
        seed: int | list[int] | None = None,
        default_fparam: list | None = None,
        moe: dict[str, Any] | None = None,
        element_experts: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            var_name="energy",
            ntypes=ntypes,
            dim_descrpt=dim_descrpt,
            dim_out=1,
            neuron=neuron,
            resnet_dt=resnet_dt,
            numb_fparam=numb_fparam,
            numb_aparam=numb_aparam,
            dim_case_embd=dim_case_embd,
            rcond=rcond,
            tot_ener_zero=tot_ener_zero,
            trainable=trainable,
            atom_ener=atom_ener,
            vacuum_ref=vacuum_ref,
            activation_function=activation_function,
            precision=precision,
            layer_name=layer_name,
            use_aparam_as_mask=use_aparam_as_mask,
            spin=spin,
            mixed_types=mixed_types,
            exclude_types=exclude_types,
            type_map=type_map,
            seed=seed,
            default_fparam=default_fparam,
            moe=moe,
        )

        self.element_experts = None
        if element_experts is not None:
            if moe is not None or not mixed_types or dim_case_embd:
                raise ValueError(
                    "element_experts requires a shared energy fitting without `moe` or a case embedding"
                )
            self.element_experts = expert_options(
                element_experts, "layers", list(range(1, len(neuron) + 1))
            )
            self._set_layer_experts(
                [
                    ElementExpertUpdate(
                        layer.w.shape[0],
                        layer.w.shape[1],
                        ntypes,
                        self.element_experts,
                        precision=precision,
                        trainable=self.trainable[i],
                        seed=child_seed(seed, ntypes + i + 1),
                    )
                    if i + 1 in self.element_experts["layers"]
                    else None
                    for i, layer in enumerate(self.nets[()].layers[:-1])
                ]
            )

    def _set_layer_experts(self, updates: list) -> None:
        self.layer_experts = updates

    def has_experts(self) -> bool:
        """Whether either expert parameterization is active."""
        return self.element_experts is not None or super().has_experts()

    def expert_options(self) -> dict:
        """Report the fitting options for checkpoint reconstruction."""
        return {**super().expert_options(), "element_experts": self.element_experts}

    def _fitting_route(self, atype: Any, condition: Any) -> Any:
        if self.element_experts is None:
            return super()._fitting_route(atype, condition)
        prob = self.element_experts.get("mat_prob", 0.0)
        return atype, None if condition is None else condition.element_keep(prob)

    def _run_expert_net(
        self, x: Any, route: Any, *, return_middle: bool = False
    ) -> tuple:
        if self.element_experts is None:
            return super()._run_expert_net(x, route, return_middle=return_middle)
        net = self.nets[()]
        atype, keep = route
        for i, update in enumerate(self.layer_experts):
            hidden = net.layers[i](x)
            x = hidden if update is None else hidden + update.call(x, atype, keep)
        return (x if return_middle else None), net.call_last(x)

    def merge_experts(self, scenario: Any) -> Any:
        """Merge each selected hidden layer independently."""
        if self.element_experts is None:
            return super().merge_experts(scenario)
        options = merged_options(self.element_experts, scenario)
        data = self.serialize()
        if options is None:
            data.pop("element_experts")
            data.pop("layer_experts")
            data["@version"] = 5
        else:
            data["element_experts"] = options
            data["layer_experts"] = [
                None if update is None else update.merge()
                for update in self.layer_experts
            ]
        return type(self).deserialize(data)

    @classmethod
    def deserialize(cls, data: dict) -> "GeneralFitting":
        data = data.copy()
        check_version_compatibility(data.pop("@version", 1), 6, 1)
        updates = data.pop("layer_experts", None)
        data.pop("var_name")
        data.pop("dim_out")
        obj = super().deserialize(data)
        if updates is not None:
            obj._set_layer_experts(
                [
                    None if record is None else ElementExpertUpdate.deserialize(record)
                    for record in updates
                ]
            )
        return obj

    def serialize(self) -> dict:
        """Serialize the fitting to dict."""
        data = {**super().serialize(), "type": "ener"}
        if self.element_experts is not None:
            data["@version"] = 6
            data["element_experts"] = self.element_experts.copy()
            data["layer_experts"] = [
                None if update is None else update.serialize()
                for update in self.layer_experts
            ]
        return data
