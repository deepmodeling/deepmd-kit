# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.dpmodel.definition.precision import (
    DEFAULT_PRECISION,
)
from deepmd.dpmodel.fitting.projection.invariant import (
    InvarFitting,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.fitting.projection.network import (
        GeneralFitting,
    )


@InvarFitting._register_builtin("ener")
class EnergyFittingNet(InvarFitting):
    r"""Fit scalar atomic energies :math:`E_i=F_\theta(\mathcal D_i)`.

    :class:`InvarFitting` describes the network, conditioning inputs and
    isolated-atom references.
    """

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
        trainable: bool | list[bool] | None = None,
        atom_ener: list[float | None] | None = None,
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
        *,
        network_records: dict | None = None,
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
            network_records=network_records,
            moe=moe,
        )

    @classmethod
    def deserialize(cls, data: dict) -> "GeneralFitting":
        data = data.copy()
        data.pop("var_name")
        data.pop("dim_out")
        return super().deserialize(data)

    def serialize(self) -> dict:
        """Serialize the fitting to dict."""
        return {
            **super().serialize(),
            "type": "ener",
        }
