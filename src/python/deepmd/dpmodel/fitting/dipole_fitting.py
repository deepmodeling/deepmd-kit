# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    Any,
    ClassVar,
)

from deepmd.dpmodel.array_api import (
    Array,
)
from deepmd.dpmodel.fitting.base_fitting import (
    BaseFitting,
)
from deepmd.dpmodel.output_def import (
    FittingOutputDef,
    OutputVariableDef,
)
from deepmd.dpmodel.precision import (
    DEFAULT_PRECISION,
    cast_precision,
)
from deepmd.dpmodel.serialization import (
    check_version_compatibility,
)

from .general_fitting import (
    GeneralFitting,
    require_rotation_matrix,
)


@BaseFitting.register("dipole")
class DipoleFitting(GeneralFitting):
    r"""Fitting rotationally equivariant dipole of the system.

    The dipole :math:`\boldsymbol{\mu}` is computed from the fitting network output
    and the rotation matrix:

    .. math::
        \boldsymbol{\mu}^i = \mathbf{M}^i \cdot \mathbf{R}^i,

    where :math:`\mathbf{M}^i \in \mathbb{R}^{1 \times m_1}` is the output of the fitting
    network for atom :math:`i`, :math:`\mathbf{R}^i \in \mathbb{R}^{m_1 \times 3}` is
    the rotation matrix from the descriptor, and :math:`m_1` is the embedding width
    (the dimension of the rotation matrix). The fitting network is:

    .. math::
        \mathbf{M}^i = \mathcal{L}^{(n)} \circ \mathcal{L}^{(n-1)} \circ \cdots \circ \mathcal{L}^{(0)}(\mathcal{D}^i),

    where :math:`\mathcal{D}^i` is the descriptor and each layer :math:`\mathcal{L}^{(k)}`
    is a fully connected layer with an activation function.

    The common network options follow :class:`GeneralFitting`.
    ``embedding_width`` counts the basis vectors. The output definition
    requests coordinate and cell derivatives through ``r_differentiable``
    and ``c_differentiable``, respectively.
    """

    output_kind: ClassVar[str] = "dipole"
    requires_rotation: ClassVar[bool] = True
    # A constant vector offset would break rotational equivariance.
    allows_preset_bias = False
    calibrate_output = None

    def __init__(
        self,
        ntypes: int,
        dim_descrpt: int,
        embedding_width: int,
        neuron: list[int] = [120, 120, 120],
        resnet_dt: bool = True,
        numb_fparam: int = 0,
        numb_aparam: int = 0,
        dim_case_embd: int = 0,
        rcond: float | None = None,
        tot_ener_zero: bool = False,
        trainable: bool | list[bool] | None = None,
        activation_function: str = "tanh",
        precision: str = DEFAULT_PRECISION,
        layer_name: list[str | None] | None = None,
        use_aparam_as_mask: bool = False,
        spin: Any = None,
        mixed_types: bool = False,
        exclude_types: list[int] = [],
        vacuum_ref: bool = False,
        r_differentiable: bool = True,
        c_differentiable: bool = True,
        type_map: list[str] | None = None,
        seed: int | list[int] | None = None,
        default_fparam: list[float] | None = None,
        *,
        network_records: dict | None = None,
    ) -> None:
        if use_aparam_as_mask:
            raise NotImplementedError("use_aparam_as_mask is not implemented")
        if vacuum_ref:
            raise ValueError("DipoleFitting does not support vacuum_ref.")

        self.embedding_width = embedding_width
        self.r_differentiable = r_differentiable
        self.c_differentiable = c_differentiable
        super().__init__(
            var_name="dipole",
            ntypes=ntypes,
            dim_descrpt=dim_descrpt,
            neuron=neuron,
            resnet_dt=resnet_dt,
            numb_fparam=numb_fparam,
            numb_aparam=numb_aparam,
            dim_case_embd=dim_case_embd,
            rcond=rcond,
            tot_ener_zero=tot_ener_zero,
            trainable=trainable,
            activation_function=activation_function,
            precision=precision,
            layer_name=layer_name,
            use_aparam_as_mask=use_aparam_as_mask,
            spin=spin,
            mixed_types=mixed_types,
            exclude_types=exclude_types,
            vacuum_ref=False,
            type_map=type_map,
            seed=seed,
            default_fparam=default_fparam,
            network_records=network_records,
        )

    def _net_out_dim(self) -> int:
        """Return the network width before projection."""
        return self.embedding_width

    def serialize(self) -> dict:
        data = super().serialize()
        data["type"] = "dipole"
        data["embedding_width"] = self.embedding_width
        data["r_differentiable"] = self.r_differentiable
        data["c_differentiable"] = self.c_differentiable
        return data

    @classmethod
    def deserialize(cls, data: dict) -> "GeneralFitting":
        data = data.copy()
        check_version_compatibility(data.pop("@version", 1), 5, 1)
        var_name = data.pop("var_name", None)
        assert var_name == "dipole"
        return super().deserialize(data)

    def output_def(self) -> FittingOutputDef:
        return FittingOutputDef(
            [
                OutputVariableDef(
                    self.var_name,
                    [3],
                    reducible=True,
                    r_differentiable=self.r_differentiable,
                    c_differentiable=self.c_differentiable,
                ),
            ]
        )

    @cast_precision
    def call(
        self,
        descriptor: Array,
        atype: Array,
        gr: Array | None = None,
        g2: Array | None = None,
        h2: Array | None = None,
        fparam: Array | None = None,
        aparam: Array | None = None,
        return_middle_output: bool = False,
    ) -> dict[str, Array]:
        """Project dipoles onto a basis ``gr`` with shape (nf, nloc, embedding_width, 3)."""
        gr = require_rotation_matrix(gr, descriptor, self.embedding_width)
        results = self._call_common(
            descriptor,
            atype,
            fparam,
            aparam,
            return_middle_output=return_middle_output,
        )
        # Project each local row vector onto the three Cartesian components.
        coefficients = results[self.var_name]
        results[self.var_name] = (coefficients[..., None, :] @ gr)[..., 0, :]
        return results
