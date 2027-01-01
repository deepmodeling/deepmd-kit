# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    Any,
    ClassVar,
)

import array_api_compat
import numpy as np

from deepmd.dpmodel.definition.precision import (
    DEFAULT_PRECISION,
    GLOBAL_NP_FLOAT_PRECISION,
    cast_precision,
)
from deepmd.dpmodel.definition.versions import (
    check_version_compatibility,
)
from deepmd.dpmodel.fitting.projection.network import (
    GeneralFitting,
    require_rotation_matrix,
)
from deepmd.dpmodel.fitting.projection.readout import (
    BaseFitting,
)
from deepmd.dpmodel.fitting.projection.site_outputs import (
    FittingOutputDef,
    OutputVariableDef,
)
from deepmd.dpmodel.nn.state.module import (
    set_buffer,
)
from deepmd.tensors.array_api import (
    Array,
    xp_asarray_nodetach,
    xp_matmul,
)


@BaseFitting._register_builtin("polar")
class PolarFitting(GeneralFitting):
    r"""Fitting rotationally equivariant polarizability of the system.

    The polarizability tensor :math:`\boldsymbol{\alpha} \in \mathbb{R}^{3 \times 3}` is
    computed from the fitting network output and the rotation matrix
    :math:`\mathbf{R}^i \in \mathbb{R}^{m_1 \times 3}` from the descriptor,
    where :math:`m_1` is the embedding width (the dimension of the rotation matrix):

    **Diagonal fitting** (when `fit_diag=True`):

    .. math::
        \boldsymbol{\alpha}^i = \mathbf{R}^{i,T} \cdot \mathrm{diag}(\mathbf{p}^i) \cdot \mathbf{R}^i,

    where :math:`\mathbf{p}^i \in \mathbb{R}^{m_1}` is the diagonal elements of the
    local-frame polarizability predicted by the fitting network.

    **Full matrix fitting** (when `fit_diag=False`):

    .. math::
        \boldsymbol{\alpha}^i = \mathbf{R}^{i,T} \cdot \mathbf{P}^i \cdot \mathbf{R}^i,

    where :math:`\hat{\mathbf{P}}^i \in \mathbb{R}^{m_1 \times m_1}` is the raw output of
    the fitting network, and :math:`\mathbf{P}^i = \frac{1}{2}(\hat{\mathbf{P}}^i + \hat{\mathbf{P}}^{i,T})`
    is the symmetrized version. Since :math:`\mathbf{P}^i` is symmetric, the resulting
    :math:`\boldsymbol{\alpha}^i` is guaranteed to be a symmetric tensor (matrix products
    of the form :math:`A^T S A` preserve symmetry).

    The fitting network is:

    .. math::
        \mathbf{p}^i \text{ (or } \mathbf{P}^i) = \mathcal{L}^{(n)} \circ \cdots \circ \mathcal{L}^{(0)}(\mathcal{D}^i).

    The common network options follow :class:`GeneralFitting`.
    ``embedding_width`` counts the basis vectors. A scalar ``scale`` applies
    to every type. A list specifies one scale per element. With
    ``shift_diag=True``, the same scale multiplies the predicted tensor
    and the stored diagonal offset. The atomic model also applies the
    scaled isotropic part of the output bias in this mode.

    On element remapping, new rows have unit scale and zero diagonal offset.
    """

    output_kind: ClassVar[str] = "polar"
    requires_rotation: ClassVar[bool] = True

    finetune_constants = (*GeneralFitting.finetune_constants, "scale")
    _variable_names = (*GeneralFitting._variable_names, "scale", "constant_matrix")
    _type_rows = (*GeneralFitting._type_rows, ("scale", 1.0), ("constant_matrix", 0.0))
    scale: Array
    constant_matrix: Array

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
        fit_diag: bool = True,
        scale: float | list[float] | None = None,
        shift_diag: bool = True,
        type_map: list[str] | None = None,
        seed: int | list[int] | None = None,
        default_fparam: list[float] | None = None,
        *,
        network_records: dict | None = None,
    ) -> None:
        if use_aparam_as_mask:
            raise NotImplementedError("use_aparam_as_mask is not implemented")
        if vacuum_ref:
            raise ValueError("PolarFitting does not support vacuum_ref.")

        self.embedding_width = embedding_width
        self.fit_diag = fit_diag
        if scale is None:
            scale = [1.0] * ntypes
        elif isinstance(scale, (int, float)) and not isinstance(scale, bool):
            scale = [float(scale)] * ntypes
        elif not isinstance(scale, list) or len(scale) != ntypes:
            raise ValueError(f"Expected a scalar scale or {ntypes} per-type values.")
        super().__init__(
            var_name="polar",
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
        set_buffer(
            self,
            "scale",
            np.array(scale, dtype=GLOBAL_NP_FLOAT_PRECISION).reshape(ntypes, 1),
        )
        self.shift_diag = shift_diag
        set_buffer(
            self, "constant_matrix", np.zeros(ntypes, dtype=GLOBAL_NP_FLOAT_PRECISION)
        )

    @property
    def allows_preset_bias(self) -> bool:
        """Only a shifted diagonal reads an assigned isotropic bias."""
        return self.shift_diag

    def _net_out_dim(self) -> int:
        """Return the network width before projection."""
        return (
            self.embedding_width
            if self.fit_diag
            else self.embedding_width * self.embedding_width
        )

    def serialize(self) -> dict:
        data = super().serialize()
        data["type"] = "polar"
        data["@version"] = 6
        data["embedding_width"] = self.embedding_width
        data["fit_diag"] = self.fit_diag
        data["shift_diag"] = self.shift_diag
        return data

    @classmethod
    def deserialize(cls, data: dict) -> "GeneralFitting":
        data = data.copy()
        check_version_compatibility(data.pop("@version", 1), 6, 1)
        var_name = data.pop("var_name", None)
        assert var_name == "polar"
        return super().deserialize(data)

    def output_def(self) -> FittingOutputDef:
        return FittingOutputDef(
            [
                OutputVariableDef(
                    "polarizability",
                    [3, 3],
                    reducible=True,
                ),
            ]
        )

    def _type_scale(self, atype: Array, like: Array) -> Array:
        """Gather per-element scales in the precision and namespace of the output."""
        xp = array_api_compat.array_namespace(like)
        scale = xp_asarray_nodetach(
            xp, self.scale, dtype=like.dtype, device=array_api_compat.device(like)
        )
        rows = xp.take(scale, xp.reshape(atype, (-1,)), axis=0)
        return xp.reshape(rows, (*atype.shape, 1))

    def calibrate_output(
        self, value: Array, atype: Array, bias: Array, std: Array
    ) -> Array:
        """Shift only the isotropic component to preserve rotational equivariance."""
        if not self.shift_diag:
            return value
        xp = array_api_compat.array_namespace(value)
        device = array_api_compat.device(value)
        bias = xp_asarray_nodetach(xp, bias, dtype=value.dtype, device=device)
        trace_mean = xp.mean(xp.linalg.diagonal(bias), axis=-1)
        shift = trace_mean[atype][..., None] * self._type_scale(atype, value)
        eye = xp.eye(3, dtype=value.dtype, device=device)
        return value + shift[..., None] * eye

    @cast_precision
    def forward(
        self,
        descriptor: Array,
        atype: Array,
        gr: Array | None = None,
        g2: Array | None = None,
        h2: Array | None = None,
        fparam: Array | None = None,
        aparam: Array | None = None,
        feature_outputs: dict[str, Array] | None = None,
    ) -> dict[str, Array]:
        """Project the fitted matrix into Cartesian coordinates.

        The descriptor basis ``gr`` has shape (nf, nloc, embedding_width, 3).
        """
        xp = array_api_compat.array_namespace(descriptor, atype)
        gr = require_rotation_matrix(gr, descriptor, self.embedding_width)
        results = self._call_common(
            descriptor,
            atype,
            fparam,
            aparam,
            feature_outputs=feature_outputs,
        )
        out = results.pop(self.var_name)
        scale_atype = self._type_scale(atype, out)
        out = out * scale_atype

        # Contract R^T P R on each node. Diagonal P scales the rows of R.
        if self.fit_diag:
            out = out[..., None] * gr
        else:
            out = xp.reshape(
                out, (*atype.shape, self.embedding_width, self.embedding_width)
            )
            out = (out + xp.matrix_transpose(out)) / 2
            out = xp_matmul(out, gr)
        out = xp_matmul(xp.matrix_transpose(gr), out)
        if self.shift_diag:
            constant_matrix = xp_asarray_nodetach(
                xp,
                self.constant_matrix,
                dtype=out.dtype,
                device=array_api_compat.device(out),
            )
            types = xp.reshape(atype, (-1,))
            bias = xp.reshape(xp.take(constant_matrix, types, axis=0), atype.shape)
            bias = bias[..., None] * scale_atype
            eye = xp.eye(3, dtype=out.dtype, device=array_api_compat.device(out))
            out = out + bias[..., None] * eye
        results["polarizability"] = out
        return results
