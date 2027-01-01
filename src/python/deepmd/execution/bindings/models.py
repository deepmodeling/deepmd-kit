# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tensor state and graph evaluation for physical model definitions."""

from typing import (
    Any,
    Self,
)

import torch

from deepmd.checkpoint.definition import (
    record_definition,
)
from deepmd.dpmodel import model as dp
from deepmd.dpmodel.model.base_model import BaseModel as BaseModelDP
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
from deepmd.execution.heads import (
    BaseFitting,
)
from deepmd.execution.programs.canonical import (
    CanonicalEnergy,
)
from deepmd.execution.programs.graph import (
    internal_graph_output,
)


class BaseModel(BaseModelDP, registry=BaseModelDP):
    """Bind physical model definitions to PyTorch modules."""

    _descriptor_base = BaseDescriptor
    _fitting_base = BaseFitting

    @property
    def definition(self) -> dict[str, Any]:
        """Return the construction options in the current element order."""
        return record_definition(self, self._definition)

    @definition.setter
    def definition(self, value: dict[str, Any]) -> None:
        self._definition = value
        if (names := (value.get("info") or {}).get("observed_type")) is not None:
            self.atomic_model.observed_type = names

    @classmethod
    @torch.inference_mode(False)
    def deserialize(cls, data: dict) -> Self:
        """Restore tensors usable by the force and virial autograd graph."""
        return super().deserialize(data)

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


class EnergyModel(CanonicalEnergy, DPModel):
    """Evaluate energies, Cartesian derivatives and compact deployment graphs."""


class LinearEnergyModel(EnergyModel):
    """Register additive terms under their ordered checkpoint keys."""

    atomic_model_cls = LinearEnergyAtomicModel


class DPZBLModel(EnergyOutput, DPModel):
    """Bind the learned and tabulated atomic modules to the switching potential."""

    full_graph_head = False
    atomic_model_cls = DPZBLLinearEnergyAtomicModel


class UniMolPretrainModel(UniMolPretrainOutput, DPModel):
    """Register the token backbone and its pretraining heads."""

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
