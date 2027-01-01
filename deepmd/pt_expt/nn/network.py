# SPDX-License-Identifier: LGPL-3.0-or-later
import math
from typing import (
    Any,
    ClassVar,
)

import torch

from deepmd.dpmodel.common import (
    NativeOP,
)
from deepmd.dpmodel.nn.expert_linear import (
    EXPERT_VARIANTS,
    MAP_EXPERT_ATTRS,
)
from deepmd.dpmodel.nn.network import EmbeddingNet as EmbeddingNetDP
from deepmd.dpmodel.nn.network import ExpertFittingNet as ExpertFittingNetDP
from deepmd.dpmodel.nn.network import ExpertLayer as ExpertLayerDP
from deepmd.dpmodel.nn.network import FittingNet as FittingNetDP
from deepmd.dpmodel.nn.network import LayerNorm as LayerNormDP
from deepmd.dpmodel.nn.network import NativeLayer as NativeLayerDP
from deepmd.dpmodel.nn.network import NetworkCollection as NetworkCollectionDP
from deepmd.dpmodel.nn.network import (
    make_multilayer_network,
)
from deepmd.pt_expt.common import (
    register_dpmodel_mapping,
    to_torch_array,
    torch_module,
)


class NativeLayer(NativeLayerDP, torch.nn.Module):
    """Torch affine layer with traceable tensor operations and plain parameters.

    Native PyTorch operations preserve the FX proxy graph through the
    coordinate derivatives used to export force and virial predictions.
    """

    # Restoring the dtype of the input after the affine map would undo an
    # enclosing ``torch.autocast`` region and defeat mixed precision across a
    # stack of these layers. An owner that autocasts sets this to ``True`` on
    # the layers inside its region; every other layer keeps the default.
    autocast_output: bool = False

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        torch.nn.Module.__init__(self)
        NativeLayerDP.__init__(self, *args, **kwargs)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return torch.nn.Module.__call__(self, *args, **kwargs)

    # Arrays of the layer that are parameters when the layer is trainable.
    _PARAMETER_NAMES: ClassVar[frozenset[str]] = frozenset({"w", "b", "idt"})

    def __setattr__(self, name: str, value: Any) -> None:
        if name in self._PARAMETER_NAMES and "_parameters" in self.__dict__:
            val = to_torch_array(value)
            if val is None:
                if name in self._parameters:
                    self._parameters[name] = None
                    return None
                if name in self._buffers:
                    self._buffers[name] = None
                    return None
                return super().__setattr__(name, None)
            if self.trainable:
                param = (
                    value
                    if isinstance(value, torch.nn.Parameter)
                    else torch.nn.Parameter(val, requires_grad=True)
                )
                if name in self._parameters:
                    self._parameters[name] = param
                    return None
                return super().__setattr__(name, param)
            if name in self._buffers:
                self._buffers[name] = val
                return None
            # Register on first assignment so tensors are in state_dict and moved by .to().
            self.register_buffer(name, val)
            return None
        return super().__setattr__(name, value)

    def call(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass using pure torch ops.

        Overrides dpmodel's ``call()`` to ensure compatibility with
        ``make_fx`` (``torch.fx.experimental.proxy_tensor``).

        The dpmodel implementation uses ``self.w[...]`` and
        ``array_api_compat.array_namespace(x).matmul(…)`` for
        backend-agnostic array operations.  Both patterns break under
        ``make_fx``'s ``ProxyTorchDispatchMode``:

        - ``self.w[...]`` emits ``aten.alias`` which the proxy mode
          cannot dispatch.
        - ``array_api_compat`` re-enters ``torch.matmul`` via Python,
          hitting ``__torch_function__`` which the proxy mode returns
          ``NotImplemented`` for.

        This override uses ``torch.matmul``, ``torch.cat``, and
        ``_torch_activation`` directly, sidestepping both issues.
        """
        if self.w is None or self.activation_function is None:
            raise ValueError("w, b, and activation_function must be set")
        if x.ndim == 2 and x.shape[1] == 1:
            # For (N, 1) with strides (1, 1), mm backward tests N == 1 to
            # choose a column-major gradient. N can count selected edges or
            # angles and is unknown during tracing. Give the column strides
            # (1, N) explicitly, including after an autocast dtype conversion.
            x = x.squeeze(-1).contiguous().unsqueeze(0).mT
        y = torch.matmul(x, self.w)
        if self.b is not None:
            y = y + self.b
        return self._activate(x, y)

    def _activate(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Apply the activation, timestep, and residual operations using pure torch ops."""
        if not self.autocast_output and y.dtype != x.dtype:
            y = y.to(x.dtype)
        y = _torch_activation(y, self.activation_function)
        if self.idt is not None:
            y = y * self.idt
        if self.resnet and self.w.shape[1] == self.w.shape[0]:
            y = y + x
        elif self.resnet and self.w.shape[1] == 2 * self.w.shape[0]:
            y = y + torch.cat([x, x], dim=-1)
        return y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.call(x)


def _torch_activation(x: torch.Tensor, name: str) -> torch.Tensor:
    """Apply activation function using native torch ops.

    The dpmodel ``get_activation_fn`` returns closures that call
    ``array_api_compat.array_namespace(x).tanh(x)`` etc.  Under
    ``make_fx`` proxy tracing, the ``array_api_compat`` indirection
    triggers ``__torch_function__`` dispatch failures.  This function
    calls ``torch.tanh`` and friends directly to avoid the issue.
    """
    name = name.lower()
    if name == "tanh":
        return torch.tanh(x)
    elif name == "relu":
        return torch.relu(x)
    elif name in ("gelu", "gelu_tf"):
        return torch.nn.functional.gelu(x, approximate="tanh")
    elif name == "gelu_erf":
        # Exact GELU; the two names above are the tanh approximation.
        return torch.nn.functional.gelu(x, approximate="none")
    elif name == "relu6":
        return torch.clamp(x, min=0.0, max=6.0)
    elif name == "softplus":
        return torch.nn.functional.softplus(x)
    elif name == "sigmoid":
        return torch.sigmoid(x)
    elif name == "silu":
        return torch.nn.functional.silu(x)
    elif name.startswith("silut") or name.startswith("custom_silu"):
        threshold = float(name.split(":")[-1]) if ":" in name else 3.0
        sig_t = 1.0 / (1.0 + math.exp(-threshold))
        slope = sig_t + threshold * sig_t * (1.0 - sig_t)
        const = threshold * sig_t
        silu = x * torch.sigmoid(x)
        tanh_branch = torch.tanh(slope * (x - threshold)) + const
        return torch.where(x < threshold, silu, tanh_branch)
    elif name in ("none", "linear"):
        return x
    else:
        raise NotImplementedError(name)


@torch_module
class NativeNet(make_multilayer_network(NativeLayer, NativeOP)):
    def __init__(self, layers: list[dict] | None = None) -> None:
        super().__init__(layers)
        self.layers = torch.nn.ModuleList(self.layers)


class EmbeddingNet(EmbeddingNetDP, torch.nn.Module):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        torch.nn.Module.__init__(self)
        EmbeddingNetDP.__init__(self, *args, **kwargs)
        # EmbeddingNetDP.__init__ creates dpmodel NativeLayer instances.
        # Convert to pt_expt NativeLayer and wrap in ModuleList.
        self.layers = torch.nn.ModuleList(
            [NativeLayer.deserialize(layer.serialize()) for layer in self.layers]
        )

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return torch.nn.Module.__call__(self, *args, **kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.call(x)


register_dpmodel_mapping(
    EmbeddingNetDP,
    lambda v: EmbeddingNet.deserialize(v.serialize()),
)


class FittingNet(FittingNetDP, torch.nn.Module):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        torch.nn.Module.__init__(self)
        FittingNetDP.__init__(self, *args, **kwargs)
        # Convert dpmodel layers to pt_expt NativeLayer
        self.layers = torch.nn.ModuleList(
            [NativeLayer.deserialize(layer.serialize()) for layer in self.layers]
        )

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return torch.nn.Module.__call__(self, *args, **kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.call(x)


register_dpmodel_mapping(
    FittingNetDP,
    lambda v: FittingNet.deserialize(v.serialize()),
)


class ExpertLayer(ExpertLayerDP, NativeLayer):
    """PyTorch layer wrapping dpmodel's ``ExpertLayer``.

    The MoE weights are parameters like the weights of the plain layer.
    The affine map is the array-API one of the dpmodel class, and what
    follows it is that of the plain PyTorch layer.
    """

    _PARAMETER_NAMES: ClassVar[frozenset[str]] = NativeLayer._PARAMETER_NAMES | set(
        MAP_EXPERT_ATTRS
    )

    def forward(self, x: torch.Tensor, weights: Any) -> torch.Tensor:
        return self.call(x, weights)


EXPERT_VARIANTS[NativeLayer] = ExpertLayer

register_dpmodel_mapping(
    ExpertLayerDP,
    lambda v: ExpertLayer.deserialize(v.serialize()),
)


class ExpertFittingNet(ExpertFittingNetDP, FittingNet):
    """PyTorch fitting network of expert layers.

    It is the plain PyTorch fitting network with the layers of the dpmodel
    class.
    """


register_dpmodel_mapping(
    ExpertFittingNetDP,
    lambda v: ExpertFittingNet.deserialize(v.serialize()),
)


@torch_module
class NetworkCollection(NetworkCollectionDP):
    NETWORK_TYPE_MAP: ClassVar[dict[str, type]] = {
        "network": NativeNet,
        "embedding_network": EmbeddingNet,
        "fitting_network": FittingNet,
        "expert_fitting_network": ExpertFittingNet,
    }

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._module_networks = torch.nn.ModuleDict()
        super().__init__(*args, **kwargs)

    def __setitem__(self, key: int | tuple, value: Any) -> None:
        idx = self._convert_key(key)
        super().__setitem__(key, value)
        net = self._networks[idx]
        key_str = str(idx)
        if isinstance(net, torch.nn.Module):
            self._module_networks[key_str] = net
        elif key_str in self._module_networks:
            del self._module_networks[key_str]


register_dpmodel_mapping(
    NetworkCollectionDP,
    lambda v: NetworkCollection.deserialize(v.serialize()),
)


class LayerNorm(LayerNormDP, NativeLayer):
    pass


register_dpmodel_mapping(
    NativeLayerDP,
    lambda v: NativeLayer.deserialize(v.serialize()),
)

register_dpmodel_mapping(
    LayerNormDP,
    lambda v: LayerNorm.deserialize(v.serialize()),
)


from deepmd.dpmodel.nn.network import Identity as IdentityDP


@torch_module
class Identity(IdentityDP):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.call(x)


register_dpmodel_mapping(
    IdentityDP,
    lambda v: Identity(),
)
