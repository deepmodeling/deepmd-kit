# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tensor state and graph evaluation for physical model definitions."""

from typing import (
    Any,
)

import numpy as np
import torch

from deepmd.dpmodel import model as dp
from deepmd.dpmodel.common import (
    to_numpy_array,
)
from deepmd.dpmodel.model.base_model import BaseModel as BaseModelDP
from deepmd.dpmodel.model.density_model import (
    DensityModelBase,
)
from deepmd.dpmodel.model.dp_model import (
    DPModelBase,
)
from deepmd.dpmodel.model.model_factory import (
    ModelFactory,
)
from deepmd.dpmodel.model.native_spin_model import (
    NativeSpinModelBase,
)
from deepmd.execution.bindings import (
    atomic_model,
)
from deepmd.execution.bindings.atomic_model import (
    BaseAtomicModel,
    DPAtomicModel,
    DPUniMolAtomicModel,
    DPZBLLinearEnergyAtomicModel,
    LinearEnergyAtomicModel,
)
from deepmd.execution.bindings.forward import (
    TorchModel,
)
from deepmd.execution.bindings.spin import (
    VirtualSiteEnergy,
)
from deepmd.execution.descriptors import (
    BaseDescriptor,
)
from deepmd.execution.graph import (
    internal_graph_output,
)
from deepmd.execution.heads import (
    BaseFitting,
)
from deepmd.execution.programs.canonical import (
    CanonicalEnergy,
)


class BaseModel(BaseModelDP, registry=BaseModelDP):
    """Bind physical model definitions to PyTorch modules."""

    _descriptor_base = BaseDescriptor
    _fitting_base = BaseFitting

    @staticmethod
    def _validate_plugin(cls: type) -> None:
        """Require a model to implement the graph lower."""
        graph = getattr(cls, "forward_common_lower_graph", None)
        if (
            not callable(graph)
            or getattr(graph, "__isabstractmethod__", False)
            or any(
                callable(getattr(cls, method, None))
                for method in (
                    "call_lower",
                    "call_common_lower",
                    "forward_lower",
                    "forward_common_lower",
                )
            )
        ):
            raise TypeError(
                f"Model {cls.__name__} must implement forward_common_lower_graph "
                "without a fixed-width neighbor-list lower."
            )


class DPModel(DPModelBase, TorchModel, BaseModel):
    """Evaluate a fitted quantity on rectangular or frame-segmented inputs."""

    graph_exportable = True
    atomic_model_cls = DPAtomicModel
    forward = DPModelBase.call

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if not self.full_graph_head and isinstance(self.atomic_model, DPAtomicModel):
            self.full_graph_head = self.atomic_model.fitting_net.full_graph_head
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
        """Return flat atomic and per-frame predictions for a frame-major batch."""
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


class EnergyModel(CanonicalEnergy, DPModel):
    """Evaluate energies, Cartesian derivatives and compact deployment graphs."""


class LinearEnergyModel(EnergyModel):
    """Register additive terms under their ordered checkpoint keys."""

    atomic_model_cls = LinearEnergyAtomicModel


class DPZBLModel(DPModel):
    """Bind the learned and tabulated atomic modules to the switching potential."""

    output_kind = dp.DPZBLModel.output_kind
    atomic_model_cls = DPZBLLinearEnergyAtomicModel


class UniMolPretrainModel(DPModel):
    """Register the token backbone and its pretraining heads."""

    output_kind = dp.UniMolPretrainModel.output_kind
    atomic_model_cls = DPUniMolAtomicModel


class DensityModel(DensityModelBase, DPModel):
    """Use query coordinates at the PyTorch forward boundary."""

    forward = DensityModelBase.call


class SpinModel(VirtualSiteEnergy, BaseModel):
    """Restore the virtual-site backbone with differentiable components."""


class NativeSpinEnergyModel(NativeSpinModelBase, EnergyModel):
    """Differentiate the graph energy with respect to positions and native spins."""

    _atomic_base = BaseAtomicModel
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


BaseModel._implementations = {
    dp.DPModel: DPModel,
    dp.EnergyModel: EnergyModel,
    dp.LinearEnergyModel: LinearEnergyModel,
    dp.DPZBLModel: DPZBLModel,
    dp.UniMolPretrainModel: UniMolPretrainModel,
    dp.DensityModel: DensityModel,
    dp.SpinModel: SpinModel,
    dp.NativeSpinEnergyModel: NativeSpinEnergyModel,
}

_FACTORY = ModelFactory(BaseModel, atomic_model)


def build_model(data: dict, state: dict[str, Any] | None, prefix: str) -> BaseModel:
    """Allocate a task using any pair grids recorded in the checkpoint.

    Spline intervals determine buffer shapes before strict state loading.
    Switching potentials use the second term. Additive potentials keep
    the order and element maps declared by the composition.
    """
    if state is not None and "use_srtab" in data:
        data = {**data, "use_srtab": _pair_table(state, prefix, 1)}
    elif state is not None and "models" in data:
        children = [
            {**child, "tab_file": _pair_table(state, prefix, index)}
            if child.get("type") == "pairtab"
            else child
            for index, child in enumerate(data["models"])
        ]
        data = {**data, "models": children}
    return _FACTORY.get_model(data)


def _pair_table(
    state: dict[str, Any], prefix: str, index: int
) -> tuple[np.ndarray, np.ndarray]:
    """Read independent, host-side copies of one selected task's spline buffers."""
    prefix = f"{prefix}atomic_model.models.{index}."
    info = state.get(prefix + "tab_info")
    data = state.get(prefix + "tab_data")
    if info is None or data is None:
        raise ValueError(
            f"Missing pair table at {prefix!r}. Expected tab_info and tab_data."
        )
    return to_numpy_array(info).copy(), to_numpy_array(data).copy()
