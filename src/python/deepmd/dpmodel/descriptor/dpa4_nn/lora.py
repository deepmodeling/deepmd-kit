# SPDX-License-Identifier: LGPL-3.0-or-later
"""Standalone low-rank adapters for NumPy DPA4 objects.

The adapters factor a weight update per degree for SO(3) and per absolute
order for SO(2). ``apply_lora_to_sezm`` injects the adapters and selects
trainable components. ``build_merged_state_dict`` folds them into flat arrays,
while ``merge_lora_into_base`` replaces the adapters in the object itself.

The training factory accepts an absent or null ``lora`` option. It does not
bind these adapters to the training optimizer or checkpoint pipeline.
"""

from __future__ import (
    annotations,
)

import math
from copy import (
    deepcopy,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import array_api_compat
import numpy as np

from deepmd.dpmodel.array_api import (
    NativeOP,
    to_numpy_array,
    xp_asarray_nodetach,
    xp_einsum,
    xp_matmul,
)
from deepmd.dpmodel.binding import (
    parameter_list,
    set_buffer,
    set_parameter,
)
from deepmd.dpmodel.precision import (
    DEFAULT_PRECISION,
    PRECISION_DICT,
)
from deepmd.dpmodel.serialization import (
    check_version_compatibility,
)

from .activation import (
    GatedActivation,
)
from .so2 import (
    SO2Linear,
)
from .so3 import (
    SO3Linear,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

    from deepmd.dpmodel.array_api import (
        Array,
    )

# ---------------------------------------------------------------------------
# LoRA adapter modules
# ---------------------------------------------------------------------------


class LoRASO3(SO3Linear):
    """
    Per-l ELoRA adapter for ``SO3Linear``.

    The frozen base has shape (lmax+1, C_in, F*C_out). The factors
    ``A_by_l`` and ``B_by_l`` share its degree axis. Each update mixes
    channels within one degree, preserving SO(3) equivariance.

    Parameters
    ----------
    lmax, in_channels, out_channels, n_focus, precision, mlp_bias, trainable, seed
        Forwarded to ``SO3Linear`` to build the frozen base weight.
    lora_rank
        LoRA rank.  Must satisfy ``lora_rank >= 1``.
    lora_alpha
        Scaling numerator; the effective scaling is ``lora_alpha / lora_rank``.
        ``None`` defaults to ``lora_alpha = lora_rank`` (scaling ``1.0``).
    """

    _record_name = "LoRASO3"

    def __init__(
        self,
        *,
        lmax: int,
        in_channels: int,
        out_channels: int,
        n_focus: int = 1,
        precision: str = DEFAULT_PRECISION,
        mlp_bias: bool = False,
        trainable: bool = False,
        seed: int | list[int] | None = None,
        lora_rank: int,
        lora_alpha: float | None = None,
    ) -> None:
        if lora_rank < 1:
            raise ValueError(f"LoRASO3 requires rank >= 1, got {lora_rank}")
        # Build a same-shape SO3Linear base; the pre-trained weight is restored
        # by ``deserialize`` afterwards.
        super().__init__(
            lmax=lmax,
            in_channels=in_channels,
            out_channels=out_channels,
            n_focus=n_focus,
            precision=precision,
            mlp_bias=mlp_bias,
            trainable=False,
            seed=seed,
        )
        self.trainable = bool(trainable)
        prec = PRECISION_DICT[self.precision.lower()]

        self.lora_rank = int(lora_rank)
        alpha_value = float(lora_alpha) if lora_alpha is not None else float(lora_rank)
        self.lora_alpha = alpha_value
        self.scaling = alpha_value / float(lora_rank)
        set_buffer(self, "lora_scaling", np.array(self.scaling, dtype=prec))

        num_l = self.lmax + 1
        rng = np.random.default_rng(seed)
        a = rng.normal(
            0.0,
            1.0 / math.sqrt(self.lora_rank),
            size=(num_l, self.lora_rank, self.in_channels),
        ).astype(prec)
        # B is zero-initialised so that the initial forward is an exact
        # identity to the base module; training backprop updates B first
        # (gradA is zero while B is zero), which is the standard LoRA
        # two-step unlock pattern and is compatible with Newton-Schulz on
        # rectangular matrices.
        b = np.zeros(
            (num_l, self.n_focus * self.out_channels, self.lora_rank), dtype=prec
        )
        set_parameter(self, "A_by_l", a, trainable=trainable)
        set_parameter(self, "B_by_l", b, trainable=trainable)

    def _compute_delta_weight(self, xp: Any, device: Any) -> Array:
        """Return ``ΔW`` with shape ``(lmax+1, C_in, F*C_out)``."""
        B_by_l = xp_asarray_nodetach(xp, self.B_by_l[...], device=device)
        A_by_l = xp_asarray_nodetach(xp, self.A_by_l[...], device=device)
        # einsum "lor,lri->lio" as a per-l batched matmul (B @ A) then transpose:
        # (L, F*Cout, R) @ (L, R, Cin) -> (L, F*Cout, Cin) -> (L, Cin, F*Cout)
        return xp.permute_dims(xp_matmul(B_by_l, A_by_l), (0, 2, 1)) * self.scaling

    def degree_weights(self) -> Array:
        """Include the per-degree update for evaluation and grid folding."""
        xp = array_api_compat.array_namespace(self.weight)
        return self.weight + self._compute_delta_weight(
            xp, array_api_compat.device(self.weight)
        )

    def _variables(self) -> dict[str, np.ndarray]:
        """Flat descriptor records store the effective affine map."""
        variables = super().serialize()["@variables"]
        variables["weight"] = to_numpy_array(self.degree_weights())
        return variables

    def call_scalar(self, x: Array) -> Array:
        """Project the scalar coefficient with the degree-zero adapter weight."""
        xp = array_api_compat.array_namespace(x)
        device = array_api_compat.device(x)
        a = xp_asarray_nodetach(xp, self.A_by_l[0, ...], device=device)
        b = xp_asarray_nodetach(xp, self.B_by_l[0, ...], device=device)
        delta = xp.permute_dims(xp_matmul(b, a), (1, 0)) * self.scaling
        weight = xp.reshape(
            xp_asarray_nodetach(xp, self.weight[0, ...], device=device) + delta,
            (self.in_channels, self.n_focus, self.out_channels),
        )
        out = xp_einsum("ndfi,ifo->ndfo", x[:, :1], weight)
        if self.mlp_bias:
            bias = xp.reshape(
                xp_asarray_nodetach(xp, self.bias[...], device=device),
                (self.n_focus, self.out_channels),
            )
            out = out + bias[None, None]
        return out

    def merge_into_base(self) -> SO3Linear:
        """Build a plain ``SO3Linear`` whose weight has absorbed the LoRA delta."""
        base = SO3Linear(
            lmax=self.lmax,
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            n_focus=self.n_focus,
            precision=self.precision,
            mlp_bias=self.mlp_bias,
            trainable=True,
            seed=None,
            init_std=0.0,
        )
        base.weight = to_numpy_array(self.degree_weights())
        if self.bias is not None:
            base.bias = to_numpy_array(self.bias)
        return base

    def serialize(self) -> dict[str, Any]:
        """Serialize the LoRASO3 to a dict."""
        data = super().serialize()
        data["config"]["lora_rank"] = self.lora_rank
        data["config"]["lora_alpha"] = self.lora_alpha
        data["@variables"]["A_by_l"] = to_numpy_array(self.A_by_l)
        data["@variables"]["B_by_l"] = to_numpy_array(self.B_by_l)
        return data

    def _load_variables(self, variables: dict[str, np.ndarray]) -> None:
        super()._load_variables(variables)
        prec = PRECISION_DICT[self.precision.lower()]
        for name in ("A_by_l", "B_by_l"):
            set_parameter(
                self,
                name,
                np.asarray(variables[name], dtype=prec),
                trainable=self.trainable,
            )


class LoRASO2(SO2Linear):
    """
    Per-``|m|``-group LoRA adapter for ``SO2Linear``.

    ``weight_m0`` (``(num_in_m0, F*num_out_m0)``) and each
    ``weight_m[i]`` (``(num_in_m, F*2*num_out_m)`` for SO(2), or
    ``(num_in_m, F*num_out_m)`` with reflection parity) get an independent 2D
    LoRA pair ``A``/``B``.  SO(2) equivariance is preserved because the
    ``|m|>0`` 2x2 complex block ``[[W_u, -W_v], [W_v, W_u]]`` stays intact
    when ``ΔW_m`` is absorbed into the concatenated ``[W_u | W_v]`` layout
    before ``_build_so2_weight`` splits it (the shared input basis ``A``
    splits naturally into ``ΔW_u = B_u A`` and ``ΔW_v = B_v A``).

    The base ``call`` logic is inherited unchanged; only ``_order_weights``
    is overridden to fold the LoRA delta into each base block, so the
    block-diagonal assembly and the parity path both apply the adapted map.
    The cost of forming each weight update is independent of the edge count.

    Parameters
    ----------
    lmax, mmax, in_channels, out_channels, n_focus, precision, mlp_bias, trainable, seed
        Forwarded to ``SO2Linear`` to build the frozen base weights.
    lora_rank
        LoRA rank.
    lora_alpha
        Scaling numerator; scaling is ``lora_alpha / lora_rank``.  ``None``
        defaults to ``lora_alpha = lora_rank`` (scaling ``1.0``).
    """

    def __init__(
        self,
        *,
        lmax: int,
        mmax: int | None = None,
        parity: bool = False,
        in_channels: int,
        out_channels: int,
        n_focus: int = 1,
        precision: str = DEFAULT_PRECISION,
        mlp_bias: bool = False,
        seed: int | list[int] | None = None,
        trainable: bool = False,
        lora_rank: int,
        lora_alpha: float | None = None,
    ) -> None:
        if lora_rank < 1:
            raise ValueError(f"LoRASO2 requires rank >= 1, got {lora_rank}")
        super().__init__(
            lmax=lmax,
            mmax=mmax,
            parity=parity,
            in_channels=in_channels,
            out_channels=out_channels,
            n_focus=n_focus,
            precision=precision,
            mlp_bias=mlp_bias,
            seed=seed,
            trainable=False,
        )
        self.trainable = bool(trainable)
        prec = PRECISION_DICT[self.precision.lower()]

        self.lora_rank = int(lora_rank)
        alpha_value = float(lora_alpha) if lora_alpha is not None else float(lora_rank)
        self.lora_alpha = alpha_value
        self.scaling = alpha_value / float(lora_rank)
        set_buffer(self, "lora_scaling", np.array(self.scaling, dtype=prec))

        rng = np.random.default_rng(seed)
        num_in_m0 = (self.lmax + 1) * self.in_channels
        num_out_m0_per_focus = (self.lmax + 1) * self.out_channels
        focus_num_out_m0 = self.n_focus * num_out_m0_per_focus
        a0 = rng.normal(
            0.0, 1.0 / math.sqrt(self.lora_rank), size=(self.lora_rank, num_in_m0)
        ).astype(prec)
        b0 = np.zeros((focus_num_out_m0, self.lora_rank), dtype=prec)
        set_parameter(self, "A_m0", a0, trainable=trainable)
        set_parameter(self, "B_m0", b0, trainable=trainable)

        a = []
        b = []
        for w in self.weight_m:
            num_in, focus_two_num_out = w.shape
            a_m = rng.normal(
                0.0, 1.0 / math.sqrt(self.lora_rank), size=(self.lora_rank, num_in)
            ).astype(prec)
            b_m = np.zeros((focus_two_num_out, self.lora_rank), dtype=prec)
            a.append(a_m)
            b.append(b_m)
        self.A_m = parameter_list(self, a, trainable=trainable)
        self.B_m = parameter_list(self, b, trainable=trainable)

    def _compute_delta_m0(self, xp: Any, device: Any) -> Array:
        """Return ``ΔW_m0`` with shape ``(num_in_m0, F*num_out_m0)``."""
        A_m0 = xp_asarray_nodetach(xp, self.A_m0[...], device=device)
        B_m0 = xp_asarray_nodetach(xp, self.B_m0[...], device=device)
        # einsum "ri,or->io" as a matmul (B @ A) then transpose:
        # (F*num_out_m0, R) @ (R, num_in_m0) -> (F*num_out_m0, num_in_m0)
        #   -> (num_in_m0, F*num_out_m0)
        return xp.permute_dims(xp_matmul(B_m0, A_m0), (1, 0)) * self.scaling

    def _compute_delta_m(self, m_idx: int, xp: Any, device: Any) -> Array:
        """Return ``ΔW_m[m_idx]`` with the same shape as ``weight_m[m_idx]``."""
        A_m = xp_asarray_nodetach(xp, self.A_m[m_idx][...], device=device)
        B_m = xp_asarray_nodetach(xp, self.B_m[m_idx][...], device=device)
        return xp.permute_dims(xp_matmul(B_m, A_m), (1, 0)) * self.scaling

    def _order_weights(
        self, xp: Any = None, device: Any = None
    ) -> tuple[Array, list[Array]]:
        """Return the base weights of every order with the LoRA deltas folded in.

        The deltas enter the concatenated ``[W_u | W_v]`` layout (or ``W_u``
        alone with reflection parity) before any reader splits it, so the dense
        assembly and the parity path both apply the adapted map.
        """
        if xp is None:
            xp = array_api_compat.array_namespace(self.weight_m0[...])
            device = array_api_compat.device(self.weight_m0[...])
        weight_m0, weights_m = super()._order_weights(xp, device)
        return weight_m0 + self._compute_delta_m0(xp, device), [
            weight + self._compute_delta_m(m_idx, xp, device)
            for m_idx, weight in enumerate(weights_m)
        ]

    def merge_into_base(self) -> SO2Linear:
        """Build a plain ``SO2Linear`` whose weights have absorbed every LoRA delta."""
        base = SO2Linear(
            lmax=self.lmax,
            mmax=self.mmax,
            parity=self.parity,
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            n_focus=self.n_focus,
            precision=self.precision,
            mlp_bias=self.mlp_bias,
            seed=None,
            trainable=True,
        )
        base._load_variables(self._variables())
        return base

    def _variables(self) -> dict[str, np.ndarray]:
        """Flat descriptor records store the effective order maps."""
        variables = super().serialize()["@variables"]
        zero, weights = self._order_weights()
        variables["weight_m0"] = to_numpy_array(zero)
        for index, weight in enumerate(weights):
            variables[f"weight_m.{index}"] = to_numpy_array(weight)
        return variables

    def serialize(self) -> dict[str, Any]:
        data = super().serialize()
        data["@class"] = "LoRASO2"
        data["config"]["lora_rank"] = self.lora_rank
        data["config"]["lora_alpha"] = self.lora_alpha
        variables = data["@variables"]
        variables["A_m0"] = to_numpy_array(self.A_m0)
        variables["B_m0"] = to_numpy_array(self.B_m0)
        for i, (a, b) in enumerate(zip(self.A_m, self.B_m, strict=True)):
            variables[f"A_m.{i}"] = to_numpy_array(a)
            variables[f"B_m.{i}"] = to_numpy_array(b)
        return data

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> LoRASO2:
        data = data.copy()
        data_cls = data.pop("@class")
        if data_cls != "LoRASO2":
            raise ValueError(f"Invalid class for LoRASO2: {data_cls}")
        version = int(data.pop("@version"))
        check_version_compatibility(version, 1, 1)
        config = data.pop("config")
        variables = data.pop("@variables")
        obj = cls(**config)
        obj._load_variables(variables)
        return obj

    def _load_variables(self, variables: dict[str, np.ndarray]) -> None:
        super()._load_variables(variables)
        prec = PRECISION_DICT[self.precision.lower()]
        for name in ("A_m0", "B_m0"):
            set_parameter(
                self,
                name,
                np.asarray(variables[name], dtype=prec),
                trainable=self.trainable,
            )
        for name in ("A_m", "B_m"):
            factors = [
                np.asarray(variables[f"{name}.{i}"], dtype=prec)
                for i in range(len(self.weight_m))
            ]
            setattr(self, name, parameter_list(self, factors, trainable=self.trainable))


# The standalone NumPy API marks modules, not individual parameter slots.
# The parameter names identify small affine scales and attention gates.
_TRAINABLE_SCALES = frozenset(
    {
        "adam_scale",
        "adam_so2_layer_scales",
        "adam_ffn_layer_scales",
        "film_scale_strength_log",
        "film_shift_strength_log",
        "adamw_attn_logit_w",
        "adamw_attn_z_bias_raw",
        "adamw_attn_gate_w",
        "adamw_focus_compete_w",
        "adamw_pseudo_query",
        "focus_compete_bias",
    }
)
_TRAINABLE_COMPONENTS = frozenset(
    {
        "fitting_net",
        "radial_embedding",
        "env_seed_embedding",
        "film_scale_norm",
        "film_shift_norm",
        "final_full_attn_res",
        "final_block_attn_res",
        "full_attn_res_so2",
        "full_attn_res_ffns",
        "block_attn_res_so2",
        "block_attn_res_ffns",
        "attn_q_proj",
        "attn_k_proj",
        "attn_qk_norm",
        "attn_output_gate_norm",
        "focus_compete_norm",
        "radial_hidden_proj",
        "so2_layer_attn_res",
    }
)


def _iter_named_modules(
    root: NativeOP, prefix: str = "", memo: set[int] | None = None
) -> Iterator[tuple[str, NativeOP]]:
    """Yield ``(dotted_name, module)`` for *root* and every nested ``NativeOP``.

    ``root`` is yielded first under *prefix*, then the walk descends into every
    attribute value that is a ``NativeOP`` and into every ``NativeOP`` element
    of a ``list``/``tuple``, building dotted paths (``attr`` and ``attr.{i}``).
    A shared-module memo de-duplicates repeated references.
    """
    if memo is None:
        memo = set()
    if id(root) in memo:
        return
    memo.add(id(root))
    yield prefix, root
    for attr, value in vars(root).items():
        if isinstance(value, NativeOP):
            child = f"{prefix}.{attr}" if prefix else attr
            yield from _iter_named_modules(value, child, memo)
        elif isinstance(value, (list, tuple)):
            for i, item in enumerate(value):
                if isinstance(item, NativeOP):
                    child = f"{prefix}.{attr}.{i}" if prefix else f"{attr}.{i}"
                    yield from _iter_named_modules(item, child, memo)


def _iter_named_parameters(
    root: NativeOP,
) -> Iterator[tuple[str, NativeOP, np.ndarray]]:
    """Yield ``(dotted_name, owner, array)`` for every numpy-array parameter.

    A dpmodel "parameter" is a ``numpy`` array stored as a module attribute (or
    a ``numpy`` element of a ``list``/``tuple`` attribute, the equivalent of an
    ``nn.ParameterList``).  ``owner`` is the module holding the array; because
    the dpmodel tracks trainability per module (``module.trainable``) rather
    than per tensor, callers toggle ``owner.trainable`` where the PyTorch code
    toggles ``param.requires_grad``.
    """
    for mod_name, mod in _iter_named_modules(root):
        base = mod_name + "." if mod_name else ""
        for attr, value in vars(mod).items():
            if isinstance(value, np.ndarray):
                yield base + attr, mod, value
            elif isinstance(value, (list, tuple)):
                for i, item in enumerate(value):
                    if isinstance(item, np.ndarray):
                        yield f"{base}{attr}.{i}", mod, item


def _module_state_dict(root: NativeOP) -> dict[str, np.ndarray]:
    """Flat dotted ``{name: array}`` dict over the whole module tree."""
    return {name: value for name, _owner, value in _iter_named_parameters(root)}


def _get_submodule_or_none(root: NativeOP, path: str) -> Any:
    if not path:
        return root
    obj: Any = root
    for part in path.split("."):
        if part.isdigit() and isinstance(obj, (list, tuple)):
            index = int(part)
            obj = obj[index] if index < len(obj) else None
        else:
            obj = getattr(obj, part, None)
        if obj is None:
            return None
    return obj


def _swap_submodule(parent: Any, attr: str, new_module: NativeOP) -> None:
    """Replace ``parent.attr`` with ``new_module``.

    Numeric attribute names address ``list``/``tuple`` children (the dpmodel
    analogue of ``nn.ModuleList`` / ``nn.ParameterList`` elements) and are
    assigned by index; every other name is a plain attribute assignment.
    """
    if attr.isdigit() and isinstance(parent, (list, tuple)):
        parent[int(attr)] = new_module
    else:
        setattr(parent, attr, new_module)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def has_lora(module: NativeOP) -> bool:
    """Return ``True`` iff any submodule is a LoRA adapter."""
    return any(
        isinstance(m, (LoRASO3, LoRASO2)) for _name, m in _iter_named_modules(module)
    )


def apply_lora_to_sezm(
    model: NativeOP,
    *,
    rank: int,
    alpha: float | None = None,
) -> NativeOP:
    """
    Inject adapters into a standalone NumPy SeZM object in place.

    Freeze the base and enable the adapter factors and selected submodules.
    Existing adapters are retained. This operates on NumPy module attributes
    independently of the training factory and its parameter bindings.

    Parameters
    ----------
    model
        A ``NativeOP`` containing ``SO3Linear`` or ``SO2Linear`` submodules.
    rank
        LoRA rank applied uniformly to every adapter.
    alpha
        LoRA scaling numerator; scaling is ``alpha / rank``.  ``None``
        defaults to ``alpha = rank`` (scaling ``1.0``).

    Returns
    -------
    NativeOP
        The same ``model`` after injection (returned for chaining).
    """
    # Replace only plain projections. Existing adapters keep their factors.
    replacements: list[tuple[Any, str, NativeOP]] = []
    for name, mod in list(_iter_named_modules(model)):
        if type(mod) not in (SO3Linear, SO2Linear):
            continue
        parent_name, _, attr = name.rpartition(".")
        parent = _get_submodule_or_none(model, parent_name)
        options = {
            "lmax": mod.lmax,
            "in_channels": mod.in_channels,
            "out_channels": mod.out_channels,
            "n_focus": mod.n_focus,
            "precision": mod.precision,
            "mlp_bias": mod.mlp_bias,
            "lora_rank": rank,
            "lora_alpha": alpha,
        }
        if type(mod) is SO3Linear:
            new_mod = LoRASO3(**options)
            new_mod.weight = mod.weight
            new_mod.bias = mod.bias
        else:
            new_mod = LoRASO2(mmax=mod.mmax, parity=mod.parity, **options)
            new_mod.weight_m0 = mod.weight_m0
            new_mod.bias0 = mod.bias0
            new_mod.weight_m = list(mod.weight_m)
        replacements.append((parent, attr, new_mod))
    for parent, attr, new_mod in replacements:
        _swap_submodule(parent, attr, new_mod)

    # Resolve the selection relative to each component, whether the root
    # is a complete model, a descriptor or an individual block.
    frozen_gates = set()
    for path, mod in _iter_named_modules(model):
        if isinstance(mod, GatedActivation):
            frozen_gates.update(id(child) for _, child in _iter_named_modules(mod))
        fields = {
            name
            for name, value in vars(mod).items()
            if isinstance(value, np.ndarray)
            or (
                isinstance(value, (list, tuple))
                and any(isinstance(x, np.ndarray) for x in value)
            )
        }
        if id(mod) in frozen_gates or {"adam_type_embedding", "adam_freqs"} & fields:
            mod.trainable = False
        else:
            mod.trainable = (
                isinstance(mod, (LoRASO2, LoRASO3))
                or bool(_TRAINABLE_COMPONENTS.intersection(path.split(".")))
                or bool(_TRAINABLE_SCALES & fields)
                or any("bias" in name for name in fields)
            )
    return model


def build_merged_state_dict(
    module: NativeOP,
    state_dict: dict[str, np.ndarray] | None = None,
    *,
    prefix: str = "",
) -> dict[str, np.ndarray]:
    """
    Produce a plain (LoRA-free) state dict from a LoRA-augmented module.

    For each ``LoRASO3`` or ``LoRASO2`` submodule, fold the scaled
    low-rank product into its base weight and remove the adapter keys.

    Parameters
    ----------
    module
        The LoRA module tree supplying the adapter names and scaling factors.
        Its parameters are unchanged.
    state_dict
        Flat dictionary of arrays to update in place. If omitted, the
        function copies the arrays from ``module``.
    prefix
        Prefix to prepend to every LoRA submodule name when looking keys
        up in ``state_dict``.  Use this when the caller has state keyed
        under an outer wrapper (for example ``"model.Default."``).

    Returns
    -------
    dict
        Flat state dict with LoRA adapters folded into base weights.
    """
    if state_dict is None:
        read = getattr(module, "_variables", None)
        if read is not None:
            return deepcopy(read())
        state = deepcopy(_module_state_dict(module))
    else:
        state = state_dict
    for name, mod in _iter_named_modules(module):
        key_prefix = prefix + name + "." if name else prefix
        if isinstance(mod, LoRASO3):
            a = state.pop(key_prefix + "A_by_l")
            b = state.pop(key_prefix + "B_by_l")
            state.pop(key_prefix + "lora_scaling", None)
            weight_key = key_prefix + "weight"
            delta = np.transpose(np.matmul(b, a), (0, 2, 1)) * mod.scaling
            state[weight_key] = state[weight_key] + delta
        elif isinstance(mod, LoRASO2):
            a_m0 = state.pop(key_prefix + "A_m0")
            b_m0 = state.pop(key_prefix + "B_m0")
            state.pop(key_prefix + "lora_scaling", None)
            w_m0_key = key_prefix + "weight_m0"
            state[w_m0_key] = (
                state[w_m0_key]
                + np.transpose(np.matmul(b_m0, a_m0), (1, 0)) * mod.scaling
            )
            for m_idx in range(len(mod.weight_m)):
                a_i = state.pop(key_prefix + f"A_m.{m_idx}")
                b_i = state.pop(key_prefix + f"B_m.{m_idx}")
                w_i_key = key_prefix + f"weight_m.{m_idx}"
                state[w_i_key] = (
                    state[w_i_key]
                    + np.transpose(np.matmul(b_i, a_i), (1, 0)) * mod.scaling
                )
    return state


def merge_lora_into_base(model: NativeOP) -> NativeOP:
    """
    Replace each adapter in a NumPy object with the corresponding merged layer.

    Use :func:`build_merged_state_dict` to obtain merged arrays while
    retaining the adapters in the original object.
    """
    replacements: list[tuple[Any, str, NativeOP]] = []
    for name, mod in list(_iter_named_modules(model)):
        if isinstance(mod, (LoRASO3, LoRASO2)):
            parent_name, _, attr = name.rpartition(".")
            parent = (
                _get_submodule_or_none(model, parent_name) if parent_name else model
            )
            replacements.append((parent, attr, mod.merge_into_base()))
    for parent, attr, new_mod in replacements:
        _swap_submodule(parent, attr, new_mod)
    return model
