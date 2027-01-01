# SPDX-License-Identifier: LGPL-3.0-or-later
"""Trainable networks with traceable PyTorch affine maps."""

from collections.abc import (
    Iterator,
)
from typing import (
    ClassVar,
)

import torch

from deepmd.dpmodel.nn.network import EmbeddingNet as EmbeddingNetDP
from deepmd.dpmodel.nn.network import ExpertFittingNet as ExpertFittingNetDP
from deepmd.dpmodel.nn.network import ExpertLayer as ExpertLayerDP
from deepmd.dpmodel.nn.network import FittingNet as FittingNetDP
from deepmd.dpmodel.nn.network import Identity as IdentityDP
from deepmd.dpmodel.nn.network import LayerNorm as LayerNormDP
from deepmd.dpmodel.nn.network import NativeLayer as NativeLayerDP
from deepmd.dpmodel.nn.network import NativeNet as NativeNetDP
from deepmd.dpmodel.nn.network import NetworkCollection as NetworkCollectionDP
from deepmd.dpmodel.nn.network import SwiGLU as SwiGLUDP
from deepmd.dpmodel.nn.network import (
    canonical_activation,
    silu_transition,
)
from deepmd.dpmodel.nn.type_embed import TypeEmbedNet as TypeEmbedNetDP
from deepmd.execution.layers.module import (
    Module,
)


class SwiGLU(Module, SwiGLUDP):
    """Point-wise SwiGLU on the last feature axis."""


class _AffineModule(Module):
    """Trainable affine shifts are optimized without weight decay."""

    def parameter_roles(self) -> Iterator[tuple[torch.Tensor, str]]:
        if self.trainable and self.b is not None:
            yield self.b, "adam"


class NativeLayer(_AffineModule, NativeLayerDP):
    """Affine layer using PyTorch operations for FX coordinate derivatives."""

    # Retain autocast output inside mixed-precision stacks. Other layers
    # restore the input precision after the affine map.
    autocast_output: bool = False

    def call(self, x: torch.Tensor) -> torch.Tensor:
        """Avoid array conversions and parameter aliases in FX proxy tracing."""
        if self.w is None or self.activation_function is None:
            raise ValueError(
                "The layer requires a weight matrix and an activation function."
            )
        if x.ndim == 2 and x.shape[1] == 1:
            # For (N, 1) with strides (1, 1), mm backward tests N == 1 to
            # choose a column-major gradient. N can count selected edges or
            # angles and is unknown during tracing. Give the column strides
            # (1, N) explicitly, including after an autocast dtype conversion.
            x = x.squeeze(-1).contiguous().unsqueeze(0).mT
        # Products of low-precision geometric inputs may require a wider
        # activation range than the stored weights.
        weight = self.w
        if weight.dtype in (torch.float16, torch.bfloat16) and x.dtype == torch.float32:
            weight = weight.float()
        y = torch.matmul(x, weight)
        if self.b is not None:
            y = y + self.b
        return self._activate(x, y)

    def _activated_branch(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if not self.autocast_output and y.dtype != x.dtype:
            y = y.to(x.dtype)
        return _torch_activation(y, self.activation_function)


def layer_operations(network: torch.nn.Module) -> tuple:
    """Read activations and residual connections from the instantiated layers."""
    return tuple(
        (
            name,
            layer.activation_function,
            getattr(layer, "resnet", None),
            getattr(layer, "autocast_output", False),
        )
        for name, layer in network.named_modules()
        if hasattr(layer, "activation_function")
    )


def _torch_activation(x: torch.Tensor, activation_function: str) -> torch.Tensor:
    """Use native activations to preserve PyTorch fusion and FX tracing."""
    name = canonical_activation(activation_function)
    if name == "tanh":
        return torch.tanh(x)
    elif name == "relu":
        return torch.relu(x)
    elif name == "gelu":
        return torch.nn.functional.gelu(x, approximate="tanh")
    elif name == "gelu_erf":
        return torch.nn.functional.gelu(x, approximate="none")
    elif name == "relu6":
        return torch.clamp(x, min=0.0, max=6.0)
    elif name == "softplus":
        return torch.nn.functional.softplus(x)
    elif name == "sigmoid":
        return torch.sigmoid(x)
    elif name == "silu":
        return torch.nn.functional.silu(x)
    elif name == "silut":
        threshold, slope, const = silu_transition(activation_function)
        silu = x * torch.sigmoid(x)
        tanh_branch = torch.tanh(slope * (x - threshold)) + const
        return torch.where(x < threshold, silu, tanh_branch)
    elif name == "linear":
        return x
    else:
        raise NotImplementedError(name)


class ExpertLayer(ExpertLayerDP, NativeLayer):
    """Affine layer with trainable increments for experts and element slots."""

    PLAIN = NativeLayer

    def parameter_roles(self) -> Iterator[tuple[torch.Tensor, str]]:
        yield from super().parameter_roles()
        if self.trainable and self.element_bias is not None:
            yield self.element_bias, "adam"
        if self.trainable and self.expert_bias is not None:
            yield self.expert_bias, "adam"


NativeLayer.expert_cls = ExpertLayer


class LayerNorm(_AffineModule, LayerNormDP):
    """Channel normalization with registered scale and shift."""


class Identity(Module, IdentityDP):
    """Identity operation with module hooks."""


class NativeNet(Module, NativeNetDP):
    layer_cls = NativeLayer


class EmbeddingNet(Module, EmbeddingNetDP):
    layer_cls = NativeLayer


class TypeEmbedNet(Module, TypeEmbedNetDP):
    """Learn type embeddings with registered network parameters."""

    embedding_cls = EmbeddingNet


class FittingNet(Module, FittingNetDP):
    layer_cls = NativeLayer


class ExpertFittingNet(Module, ExpertFittingNetDP):
    layer_cls = ExpertLayer


class NetworkCollection(Module, NetworkCollectionDP):
    NETWORK_TYPE_MAP: ClassVar[dict[str, type]] = {
        "network": NativeNet,
        "embedding_network": EmbeddingNet,
        "fitting_network": FittingNet,
        "expert_fitting_network": ExpertFittingNet,
    }

    def _bind_networks(self, networks: torch.nn.ModuleList) -> None:
        # Checkpoints store both paths. The first path determines parameter
        # names in optimizer groups, and each alias refers to the same layer.
        self._module_networks = self._networks = networks
