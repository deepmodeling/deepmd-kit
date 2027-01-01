# SPDX-License-Identifier: LGPL-3.0-or-later
"""Physical model compositions and their registered output types."""

from collections.abc import (
    Callable,
)
from typing import (
    Any,
)

from deepmd.dpmodel.composition.evaluation.atomic import (
    DPModelBase,
)
from deepmd.dpmodel.composition.evaluation.model import (
    BaseModel,
)
from deepmd.dpmodel.composition.evaluation.sites import (
    AtomicModelBinding,
)
from deepmd.dpmodel.composition.models.deep_spin import (
    SpinModelBase,
)
from deepmd.dpmodel.composition.models.density import (
    DensityModelBase,
)
from deepmd.dpmodel.composition.models.energy import (
    EnergyOutput,
)
from deepmd.dpmodel.composition.models.native_spin import (
    NativeSpinModelBase,
)
from deepmd.dpmodel.composition.models.unimol_pretrain import (
    DPUniMolAtomicModel,
    UniMolPretrainOutput,
)
from deepmd.dpmodel.composition.terms.inner_potential import (
    InnerPotentialAtomicModel,
)
from deepmd.dpmodel.composition.terms.learned import (
    DPAtomicModel,
)
from deepmd.dpmodel.composition.terms.linear import (
    LinearEnergyAtomicModel,
)
from deepmd.dpmodel.composition.terms.pairtab import (
    PairTabAtomicModel,
)
from deepmd.dpmodel.composition.terms.switch import (
    DPZBLLinearEnergyAtomicModel,
)
from deepmd.dpmodel.nn.state.module import (
    Module,
    SharedState,
)


@BaseModel.register("standard")
class DPModel(DPModelBase, SharedState, Module, AtomicModelBinding, BaseModel):
    """Evaluate a fitted quantity on rectangular or frame-segmented inputs."""

    graph_exportable = True
    atomic_model_cls = DPAtomicModel

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # A saved neighborhood may override selection without changing the
        # head's support for training on frame-segmented batches.
        self.ragged_batches = self.full_graph_head


@BaseModel.register("ener")
class EnergyModel(EnergyOutput, DPModel):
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
    """Predict the density at independent query points."""


@BaseModel.register("spin_ener")
class SpinModel(SharedState, Module, SpinModelBase, AtomicModelBinding, BaseModel):
    """Evaluate the real sites of a paired-site energy model."""

    graph_exportable = True
    ragged_batches = False
    forward = DPModelBase.forward


@BaseModel.register("native_spin")
class NativeSpinEnergyModel(NativeSpinModelBase, EnergyModel):
    """Condition the energy on the magnetic moments of the physical atoms."""


# Extensions can inherit a built-in class while changing its equation.
# Only the exact registered types support the built-in trace and fusion rules.
BUILTIN_ATOMIC_MODELS = frozenset(
    {
        DPAtomicModel,
        DPUniMolAtomicModel,
        DPZBLLinearEnergyAtomicModel,
        InnerPotentialAtomicModel,
        LinearEnergyAtomicModel,
        PairTabAtomicModel,
    }
)
BUILTIN_MODELS = frozenset(
    {
        DPModel,
        DPZBLModel,
        DensityModel,
        EnergyModel,
        LinearEnergyModel,
        NativeSpinEnergyModel,
        SpinModel,
        UniMolPretrainModel,
    }
)


def _graph_methods(model: Any) -> tuple[Callable, ...]:
    """Identify the selector and the operations replaced by a compact graph."""
    return (
        model.select_computation,
        model._select_neighborhood,
        model.forward,
        model._site_outputs,
        model._reduce_outputs,
    )


# Capture the equations at registration. The type alone does not identify
# the effective methods of an individual module.
_GRAPH_METHODS = {
    cls: _graph_methods(cls)
    for cls in BUILTIN_MODELS
    if cls.forward is DPModelBase.forward
}


def has_graph_reduction(model: Any) -> bool:
    """Whether the selected model implements its registered graph reduction."""
    methods = _GRAPH_METHODS.get(type(model))
    return methods is not None and all(
        getattr(bound, "__func__", None) is implementation and bound.__self__ is model
        for bound, implementation in zip(_graph_methods(model), methods, strict=True)
    )
