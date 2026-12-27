# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    Any,
)

import array_api_compat
import numpy as np

from deepmd.common import (
    GLOBAL_NP_FLOAT_PRECISION,
)
from deepmd.config.type_map import (
    get_index_between_two_maps,
)
from deepmd.dpmodel import (
    DEFAULT_PRECISION,
)
from deepmd.dpmodel.array_api import (
    Array,
)
from deepmd.dpmodel.common import (
    cast_precision,
    to_numpy_array,
)
from deepmd.dpmodel.fitting.base_fitting import (
    BaseFitting,
)
from deepmd.dpmodel.output_def import (
    FittingOutputDef,
    OutputVariableDef,
    fitting_check_output,
)
from deepmd.utils.version import (
    check_version_compatibility,
)

from .general_fitting import (
    GeneralFitting,
)


@BaseFitting.register("polar")
@fitting_check_output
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

    Parameters
    ----------
    ntypes
            The number of atom types.
    dim_descrpt
            The dimension of the input descriptor.
    embedding_width : int
        The dimension of rotation matrix, m1.
    neuron
            Number of neurons :math:`N` in each hidden layer of the fitting net
    resnet_dt
            Time-step `dt` in the resnet construction:
            :math:`y = x + dt * \phi (Wx + b)`
    numb_fparam
            Number of frame parameter
    numb_aparam
            Number of atomic parameter
    rcond
            The condition number for the regression of atomic energy.
    tot_ener_zero
            Force the total energy to zero. Useful for the charge fitting.
    trainable
            If the weights of fitting net are trainable.
            Suppose that we have :math:`N_l` hidden layers in the fitting net,
            this list is of length :math:`N_l + 1`, specifying if the hidden layers and the output layer are trainable.
    activation_function
            The activation function :math:`\boldsymbol{\phi}` in the embedding net. Supported options are |ACTIVATION_FN|
    precision
            The precision of the embedding net parameters. Supported options are |PRECISION|
    layer_name : list[Optional[str]], optional
            The name of the each layer. If two layers, either in the same fitting or different fittings,
            have the same name, they will share the same neural network parameters.
    use_aparam_as_mask: bool, optional
            If True, the atomic parameters will be used as a mask that determines the atom is real/virtual.
            And the aparam will not be used as the atomic parameters for embedding.
    mixed_types
            If true, use a uniform fitting net for all atom types, otherwise use
            different fitting nets for different atom types.
    fit_diag : bool
            Fit the diagonal part of the rotational invariant polarizability matrix, which will be converted to
            normal polarizability matrix by contracting with the rotation matrix.
    scale : list[float]
            The output of the fitting net (polarizability matrix) for type i atom will be scaled by scale[i]
    shift_diag : bool
            Whether to shift the diagonal part of the polarizability matrix. The shift operation is carried out after scale.
    type_map: list[str], Optional
            A list of strings. Give the name to each type of atoms.
    default_fparam: list[float], optional
            The default frame parameter. If set, when `fparam.npy` files are not included in the data system,
            this value will be used as the default value for the frame parameter in the fitting net.
    """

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
        trainable: list[bool] | None = None,
        activation_function: str = "tanh",
        precision: str = DEFAULT_PRECISION,
        layer_name: list[str | None] | None = None,
        use_aparam_as_mask: bool = False,
        spin: Any = None,
        mixed_types: bool = False,
        exclude_types: list[int] = [],
        vacuum_ref: bool = False,
        fit_diag: bool = True,
        scale: list[float] | None = None,
        shift_diag: bool = True,
        type_map: list[str] | None = None,
        seed: int | list[int] | None = None,
        default_fparam: list[float] | None = None,
    ) -> None:
        if tot_ener_zero:
            raise NotImplementedError("tot_ener_zero is not implemented")
        if spin is not None:
            raise NotImplementedError("spin is not implemented")
        if use_aparam_as_mask:
            raise NotImplementedError("use_aparam_as_mask is not implemented")
        if layer_name is not None:
            raise NotImplementedError("layer_name is not implemented")

        self.embedding_width = embedding_width
        self.fit_diag = fit_diag
        if scale is None:
            scale = [1.0 for _ in range(ntypes)]
        else:
            if isinstance(scale, list):
                assert len(scale) == ntypes, "Scale should be a list of length ntypes."
            elif isinstance(scale, float):
                scale = [scale for _ in range(ntypes)]
            else:
                raise ValueError(
                    "Scale must be a list of float of length ntypes or a float."
                )
        self.scale = np.array(scale, dtype=GLOBAL_NP_FLOAT_PRECISION).reshape(ntypes, 1)
        self.shift_diag = shift_diag
        self.constant_matrix = np.zeros(ntypes, dtype=GLOBAL_NP_FLOAT_PRECISION)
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
            vacuum_ref=vacuum_ref,
            type_map=type_map,
            seed=seed,
            default_fparam=default_fparam,
        )

    def _net_out_dim(self) -> int:
        """Set the FittingNet output dim."""
        return (
            self.embedding_width
            if self.fit_diag
            else self.embedding_width * self.embedding_width
        )

    def __setitem__(self, key: str, value: Array) -> None:
        if key in ["constant_matrix"]:
            self.constant_matrix = value
        else:
            super().__setitem__(key, value)

    def __getitem__(self, key: str) -> Array:
        if key in ["constant_matrix"]:
            return self.constant_matrix
        else:
            return super().__getitem__(key)

    def serialize(self) -> dict:
        data = super().serialize()
        data["type"] = "polar"
        data["@version"] = 6
        data["embedding_width"] = self.embedding_width
        data["fit_diag"] = self.fit_diag
        data["shift_diag"] = self.shift_diag
        data["@variables"]["scale"] = to_numpy_array(self.scale)
        data["@variables"]["constant_matrix"] = to_numpy_array(self.constant_matrix)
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
                    r_differentiable=False,
                    c_differentiable=False,
                ),
                *self._middle_output_def(),
            ]
        )

    def change_type_map(
        self, type_map: list[str], model_with_new_type_stat: Any = None
    ) -> None:
        """Change the type related params to new ones, according to `type_map` and the original one in the model.
        If there are new types in `type_map`, statistics will be updated accordingly to `model_with_new_type_stat` for these new types.
        """
        assert self.type_map is not None, (
            "'type_map' must be defined when performing type changing!"
        )
        assert self.mixed_types, "Only models in mixed types can perform type changing!"
        remap_index, has_new_type = get_index_between_two_maps(self.type_map, type_map)
        super().change_type_map(type_map=type_map)
        if has_new_type:
            xp = array_api_compat.array_namespace(self.scale)
            extend_shape = [len(type_map), *list(self.scale.shape[1:])]
            extend_scale = xp.ones(
                extend_shape,
                dtype=self.scale.dtype,
                device=array_api_compat.device(self.scale),
            )
            self.scale = xp.concat([self.scale, extend_scale], axis=0)
            extend_shape = [len(type_map), *list(self.constant_matrix.shape[1:])]
            extend_constant_matrix = xp.zeros(
                extend_shape,
                dtype=self.constant_matrix.dtype,
                device=array_api_compat.device(self.constant_matrix),
            )
            self.constant_matrix = xp.concat(
                [self.constant_matrix, extend_constant_matrix], axis=0
            )
        self.scale = self.scale[remap_index]
        self.constant_matrix = self.constant_matrix[remap_index]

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
        """Calculate the fitting.

        Parameters
        ----------
        descriptor
            input descriptor. shape: nf x nloc x nd
        atype
            the atom type. shape: nf x nloc
        gr
            The rotationally equivariant and permutationally invariant single particle
            representation. shape: nf x nloc x ng x 3
        g2
            The rotationally invariant pair-partical representation.
            shape: nf x nloc x nnei x ng
        h2
            The rotationally equivariant pair-partical representation.
            shape: nf x nloc x nnei x 3
        fparam
            The frame parameter. shape: nf x nfp. nfp being `numb_fparam`
        aparam
            The atomic parameter. shape: nf x nloc x nap. nap being `numb_aparam`
        return_middle_output
            Whether this call also returns the input of the output layer, the
            activation after the last hidden layer, under the
            ``middle_output`` key.

        """
        xp = array_api_compat.array_namespace(descriptor, atype)
        nframes, nloc, _ = descriptor.shape
        assert gr is not None, (
            "Must provide the rotation matrix for polarizability fitting."
        )
        # (nframes, nloc, _net_out_dim)
        results = self._call_common(
            descriptor,
            atype,
            gr,
            g2,
            h2,
            fparam,
            aparam,
            return_middle_output=return_middle_output,
        )
        out = results.pop(self.var_name)
        # out = out * self.scale[atype, ...]
        # Scale and diagonal shifts are serialized as NumPy arrays. Keep that
        # portable representation, but gather them on the prediction backend
        # so direct dpmodel use does not depend on eager wrapper conversion.
        scale = xp.asarray(
            self.scale,
            dtype=out.dtype,
            device=array_api_compat.device(out),
        )
        scale_atype = xp.reshape(
            xp.take(scale, xp.reshape(atype, (-1,)), axis=0),
            (*atype.shape, 1),
        )
        out = out * scale_atype
        # (nframes * nloc, m1, 3)
        gr = xp.reshape(gr, (nframes * nloc, -1, 3))

        if self.fit_diag:
            out = xp.reshape(out, (-1, self.embedding_width))
            # out = np.einsum("ij,ijk->ijk", out, gr)
            out = out[:, :, None] * gr
        else:
            out = xp.reshape(out, (-1, self.embedding_width, self.embedding_width))
            out = (out + xp.matrix_transpose(out)) / 2
            # out = np.einsum("bim,bmj->bij", out, gr)  # (nframes * nloc, m1, 3)
            out = out @ gr
        # out = np.einsum(
        #     "bim,bmj->bij", np.transpose(gr, axes=(0, 2, 1)), out
        # )  # (nframes * nloc, 3, 3)
        out = xp.matrix_transpose(gr) @ out
        out = xp.reshape(out, (nframes, nloc, 3, 3))
        if self.shift_diag:
            # bias = self.constant_matrix[atype]
            constant_matrix = xp.asarray(
                self.constant_matrix,
                dtype=out.dtype,
                device=array_api_compat.device(out),
            )
            bias = xp.reshape(
                xp.take(
                    constant_matrix,
                    xp.reshape(atype, (-1,)),
                    axis=0,
                ),
                (nframes, nloc),
            )
            # (nframes, nloc, 1)
            bias = bias[..., None] * scale_atype
            eye = xp.eye(
                3, dtype=descriptor.dtype, device=array_api_compat.device(descriptor)
            )
            eye = xp.tile(eye, (nframes, nloc, 1, 1))
            # (nframes, nloc, 3, 3)
            bias = bias[..., None] * eye
            out = out + bias
        results["polarizability"] = out
        return results
