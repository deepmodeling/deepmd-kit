# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    Any,
    ClassVar,
)

import torch

from deepmd.dpmodel.fitting.latent_charge import (
    LatentChargeFitting as LatentChargeFittingDP,
)
from deepmd.pt_expt.common import (
    torch_module,
)


@torch_module
class LatentChargeFitting(LatentChargeFittingDP):
    """Per-atom latent charges predicted from the invariant descriptor (pt_expt).

    The per-type charge bias (``bias_atom_q``) is promoted from a buffer to an
    ``nn.Parameter``, so the trainer optimises it like the rest of the charge
    network.  The dpmodel layer adds it as a constant offset; keeping it
    trainable is what lets the charge scale of every type move instead of being
    pinned to its initial value for the whole run.
    """

    TRAINABLE_BIASES: ClassVar[tuple[str, ...]] = ("bias_atom_e",)
    """Per-type offsets of the output that stay trainable in this backend."""

    def _bias_requires_grad(self) -> bool:
        trainable = getattr(self, "trainable", None)
        if trainable is None:
            return True
        if isinstance(trainable, bool):
            return trainable
        return bool(trainable[-1]) if trainable else True

    def _network_dtype_and_device(
        self, fallback_dtype: torch.dtype, fallback_device: torch.device
    ) -> tuple[torch.dtype, torch.device]:
        for param_name, param in self.named_parameters():
            if param_name in self.TRAINABLE_BIASES:
                continue
            if param.is_floating_point():
                return param.dtype, param.device
        return fallback_dtype, fallback_device

    def __setattr__(self, name: str, value: Any) -> None:
        # A deserialized snapshot may assign the bias after construction; keep
        # the output-layer trainable flag, device, and network dtype consistent.
        if (
            name in self.TRAINABLE_BIASES
            and "_parameters" in self.__dict__
            and value is not None
        ):
            existing = self._parameters.get(name)
            raw = torch.as_tensor(value)
            if existing is not None:
                target_dtype, target_device = existing.dtype, existing.device
            else:
                target_dtype, target_device = self._network_dtype_and_device(
                    raw.dtype, raw.device
                )
            if isinstance(value, torch.nn.Parameter):
                if value.dtype != target_dtype or value.device != target_device:
                    value = torch.nn.Parameter(
                        value.detach()
                        .to(dtype=target_dtype, device=target_device)
                        .clone(),
                        requires_grad=self._bias_requires_grad(),
                    )
                else:
                    value.requires_grad_(self._bias_requires_grad())
            else:
                value = torch.nn.Parameter(
                    raw.detach().to(dtype=target_dtype, device=target_device).clone(),
                    requires_grad=self._bias_requires_grad(),
                )
        super().__setattr__(name, value)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # The bias follows the dtype and device of the network it offsets
        # (excluding the bias itself).  A float32 model that carried a float64
        # parameter would, on resume, restore float64 optimizer moments that
        # the fused float32 Adam path cannot mix with its gradients.
        bias_trainable = self._bias_requires_grad()
        for name in self.TRAINABLE_BIASES:
            existing = self._parameters.get(name)
            if existing is not None:
                dtype, device = self._network_dtype_and_device(
                    existing.dtype, existing.device
                )
                if existing.dtype != dtype or existing.device != device:
                    torch.nn.Module.__setattr__(
                        self,
                        name,
                        torch.nn.Parameter(
                            existing.detach().to(dtype=dtype, device=device).clone(),
                            requires_grad=bias_trainable,
                        ),
                    )
                else:
                    existing.requires_grad_(bias_trainable)
                continue
            tensor = self._buffers.get(name)
            if tensor is None:
                continue
            dtype, device = self._network_dtype_and_device(tensor.dtype, tensor.device)
            # `torch.nn.Module.__setattr__` drops the same-named buffer when
            # the value is a Parameter, so the promotion needs no cleanup.
            torch.nn.Module.__setattr__(
                self,
                name,
                torch.nn.Parameter(
                    tensor.detach().to(dtype=dtype, device=device).clone(),
                    requires_grad=bias_trainable,
                ),
            )
