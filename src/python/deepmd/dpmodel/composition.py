# SPDX-License-Identifier: LGPL-3.0-or-later
"""Physical model compositions and their registered output types."""

from typing import (
    Any,
)

import torch

from deepmd.dpmodel.atomic_model import (
    DPAtomicModel,
    DPUniMolAtomicModel,
    DPZBLLinearEnergyAtomicModel,
    LinearEnergyAtomicModel,
)
from deepmd.dpmodel.model.base_model import (
    BaseModel,
)
from deepmd.dpmodel.model.density_model import (
    DensityModelBase,
)
from deepmd.dpmodel.model.dp_model import (
    DPModelBase,
)
from deepmd.dpmodel.model.ener_model import (
    EnergyOutput,
)
from deepmd.dpmodel.model.native_spin_model import (
    NativeSpinModelBase,
)
from deepmd.dpmodel.model.unimol_pretrain_model import (
    UniMolPretrainOutput,
)
from deepmd.dpmodel.nn.module import (
    SharedState,
)
from deepmd.execution.bindings.forward import (
    TorchModel,
)
from deepmd.execution.bindings.spin import (
    VirtualSiteEnergy,
)
from deepmd.execution.programs.canonical import (
    CanonicalEnergy,
)
from deepmd.execution.programs.graph import (
    internal_graph_output,
)


@BaseModel.register("standard")
class DPModel(DPModelBase, SharedState, TorchModel, BaseModel):
    """Evaluate a fitted quantity on rectangular or frame-segmented inputs."""

    graph_exportable = True
    atomic_model_cls = DPAtomicModel
    forward = DPModelBase.call

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # A saved neighborhood may override selection without changing the
        # head's support for training on frame-segmented batches.
        self.ragged_batches = self.full_graph_head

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
        *,
        request: frozenset[str] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return flat atomic and per-frame predictions for a frame-major batch.

        Ragged inputs accept real atoms only (``atype >= 0``) and nonnegative
        frame counts in ``n_node`` summing to the flat atom count. Empty frames
        are allowed.
        """
        result = internal_graph_output(
            self,
            coord,
            atype,
            box,
            n_node=n_node,
            fparam=fparam,
            aparam=aparam,
            do_atomic_virial=do_atomic_virial,
            charge_spin=charge_spin,
            spin=spin,
            request=request,
        )
        return self._translate_eager_call(
            result, atype, do_atomic_virial=do_atomic_virial, request=request
        )


@BaseModel.register("ener")
class EnergyModel(CanonicalEnergy, DPModel):
    r"""Predict atomic energies and their sum :math:`E = \sum_i E_i`.

    Forces and virials are derivatives of the same total energy. For a
    uniform deformation
    :math:`\mathbf r \mapsto (I + \epsilon)\mathbf r` applied to positions
    and cell vectors, the conventions are

    .. math::

        \mathbf F_i = -\frac{\partial E}{\partial \mathbf r_i},
        \qquad
        \Xi_{ab} = -\left.\frac{\partial E}{\partial \epsilon_{ab}}\right|_{\epsilon=0}.

    When the energy depends on the deformation only through Cartesian
    coordinates, :math:`\boldsymbol{\Xi} = \sum_i \mathbf F_i \otimes \mathbf r_i`.
    """


@BaseModel.register("linear_ener")
@BaseModel.register("linear")
class LinearEnergyModel(EnergyModel):
    """Combine atomic energies from components sharing one neighbor graph.

    Each atomic energy is a weighted sum of component energies. Each component
    selects its neighborhood from the shared graph. All terms contribute
    to the gradient of the same edge vectors. An analytical bridge, for
    example, adds an inner potential to a learned energy.
    """

    atomic_model_cls = LinearEnergyAtomicModel


@BaseModel.register("zbl")
class DPZBLModel(EnergyOutput, DPModel):
    r"""Combine DP and ZBL atomic energies by a short-range switch.

    For the soft minimum neighbor distance :math:`\sigma_i`, define
    :math:`u_i=(\sigma_i-r_{\min})/(r_{\max}-r_{\min})` and

    .. math::

       s_i=\begin{cases}
       1,&\sigma_i<r_{\min},\\
       1-10u_i^3+15u_i^4-6u_i^5,
       &r_{\min}\leq\sigma_i<r_{\max},\\
       0,&\sigma_i\geq r_{\max}.
       \end{cases}

    The total energy and forces are

    .. math::

       E=\sum_i\left[(1-s_i)E_i^{\mathrm{DP}}+s_iE_i^{\mathrm{ZBL}}\right],
       \qquad
       \mathbf F_i=-\nabla_{\mathbf r_i}E.

    Thus the force also contains derivatives of the coordinate-dependent
    switching weights in the interpolation region.
    """

    full_graph_head = False
    atomic_model_cls = DPZBLLinearEnergyAtomicModel


@BaseModel.register("unimol_pretrain")
class UniMolPretrainModel(UniMolPretrainOutput, DPModel):
    """Register the token backbone and its pretraining heads."""

    atomic_model_cls = DPUniMolAtomicModel


@BaseModel.register("density")
class DensityModel(DensityModelBase, DPModel):
    """Use query coordinates at the PyTorch forward boundary."""

    forward = DensityModelBase.call


@BaseModel.register("spin_ener")
class SpinModel(SharedState, VirtualSiteEnergy, BaseModel):
    """Restore the virtual-site backbone with differentiable components."""


@BaseModel.register("native_spin")
class NativeSpinEnergyModel(NativeSpinModelBase, EnergyModel):
    """Differentiate the graph energy with respect to positions and native spins."""

    forward = NativeSpinModelBase.call

    def forward_ragged(
        self,
        coord: torch.Tensor,
        atype: torch.Tensor,
        n_node: torch.Tensor,
        spin: torch.Tensor,
        box: torch.Tensor | None = None,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        do_atomic_virial: bool = False,
        charge_spin: torch.Tensor | None = None,
        *,
        request: frozenset[str] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return native-spin predictions on a flat, frame-segmented node axis."""
        return super().forward_ragged(
            coord,
            atype,
            n_node,
            box=box,
            fparam=fparam,
            aparam=aparam,
            do_atomic_virial=do_atomic_virial,
            charge_spin=charge_spin,
            spin=spin,
            request=request,
        )


# Extensions can inherit a built-in class while changing its equation.
# Only the exact registered types support the built-in trace and fusion rules.
BUILTIN_MODELS = frozenset(BaseModel.get_plugins().values())
