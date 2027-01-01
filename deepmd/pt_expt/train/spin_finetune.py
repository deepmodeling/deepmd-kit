# SPDX-License-Identifier: LGPL-3.0-or-later
"""Learned atomic-model paths and spin-free checkpoint transfer for PyTorch."""

from collections.abc import (
    Callable,
    Iterable,
    Mapping,
)
from copy import (
    deepcopy,
)
from functools import (
    singledispatch,
)

import torch

from deepmd.dpmodel.descriptor.dpa4 import (
    DescrptDPA4,
)
from deepmd.dpmodel.descriptor.dpa4c import (
    DescrptDPA4C,
)
from deepmd.dpmodel.fitting.dpa4_ener import (
    GLUFittingNet,
)
from deepmd.dpmodel.model.native_spin_model import (
    NativeSpinModelKind,
)
from deepmd.dpmodel.nn.network import (
    FittingNet,
    NativeLayer,
)
from deepmd.dpmodel.train.finetune import (
    FinetuneRuleItem,
)
from deepmd.pt_expt.train.checkpoint import (
    iter_finetune_weights,
)


def _learned_part_path(model: torch.nn.Module) -> str | None:
    """Return the state-dict path of the learned descriptor-fitting part of a model.

    A plain model holds that part as its atomic model and a composition with
    one learned sub-model, such as a bridged one, as that sub-model, so
    fine-tuning between the two transfers the part across the paths. A model
    without a single learned part returns ``None``.
    """
    atomic_model = model.atomic_model
    if getattr(atomic_model, "descriptor", None) is not None:
        return "atomic_model."
    learned = [
        index
        for index, child in enumerate(getattr(atomic_model, "models", ()))
        if getattr(child, "descriptor", None) is not None
    ]
    return f"atomic_model.models.{learned[0]}." if len(learned) == 1 else None


@torch.no_grad()
def get_native_spin_finetune_state(
    model: torch.nn.Module,
    pretrained_model: torch.nn.Module,
    *,
    random_fitting: bool = False,
) -> dict[str, torch.Tensor]:
    """Build native-spin state from a spin-free learned atomic model.

    Type maps must already agree. The transfer matches the learned parts
    independently of analytical bridging. A magnetic plugin preserves the
    source output statistics and fitting bias. Each magnetic route starts
    with zero contribution at its interface with the pretrained model.
    Inline spin descriptors retain the target output statistics. Conversion
    of a general SO(3) source to spatially even operators projects out the
    reflection-odd couplings and can change the geometric energy.

    Parameters
    ----------
    model
        Fresh native-spin target, with its input configuration and spin mask.
    pretrained_model
        Loaded spin-free source after type-map alignment.
    random_fitting
        Whether to retain the target fitting network instead of transferring it.

    Returns
    -------
    dict[str, torch.Tensor]
        Complete state dict for a strict load into the target model.

    Raises
    ------
    ValueError
        If the learned parts, descriptor or fitting families, type maps,
        network layouts or tensor shapes are incompatible with spin-free transfer,
        or widening the fitting input changes an implicit residual connection.
    """
    path = _learned_part_path(model)
    source_path = _learned_part_path(pretrained_model)
    if path is None or source_path is None:
        raise ValueError(
            "Spin-free transfer requires one learned atomic model in each model."
        )
    if model.get_type_map() != pretrained_model.get_type_map():
        raise ValueError("Spin-free transfer requires aligned type maps.")
    learned = model.get_submodule(path.removesuffix("."))
    source = pretrained_model.get_submodule(source_path.removesuffix("."))
    descriptor = learned.descriptor
    if type(descriptor) is not type(source.descriptor):
        raise ValueError(
            "Spin-free transfer requires the same descriptor family: "
            f"source={type(source.descriptor).__name__}, "
            f"target={type(descriptor).__name__}."
        )
    if descriptor.use_spin is None or source.descriptor.use_spin is not None:
        raise ValueError(
            "Spin-free transfer requires a spin-free source descriptor and a "
            "native-spin target descriptor."
        )

    expanded = _expanded_spin_state(
        descriptor, source, learned, random_fitting=random_fitting
    )
    if not random_fitting:
        _validate_fitting_networks(source.fitting_net, learned.fitting_net)
    state = model.state_dict()
    transfer_outputs = (
        not random_fitting
        and isinstance(descriptor, (DescrptDPA4, DescrptDPA4C))
        and descriptor.has_additive_spin_energy()
    )
    if (
        transfer_outputs
        and source.fitting_net.vacuum_ref != learned.fitting_net.vacuum_ref
    ):
        if not (
            source.fitting_net.uniform_conditioning()
            and learned.fitting_net.uniform_conditioning()
        ):
            raise ValueError(
                "Conditional spin transfer requires matching vacuum references. "
                "A frame- or atom-dependent reference cannot be folded into a bias."
            )
        if source.fitting_net.vacuum_ref:
            source = deepcopy(source).eval()
            source.fold_vacuum_reference()
    for key, value in iter_finetune_weights(source.state_dict()):
        target_key = path + key
        if target_key not in state or key in {"out_bias", "out_std"}:
            continue
        if not transfer_outputs and key.endswith("bias_atom_e"):
            continue
        if random_fitting and not key.startswith("descriptor."):
            continue
        if key in expanded:
            state[target_key] = expanded[key]
        else:
            _check_shape(key, value.shape, state[target_key].shape)
            state[target_key] = value.detach().clone()
    if transfer_outputs:
        _transfer_output_statistics(model, pretrained_model, path, source_path, state)
    return state


def _transfer_output_statistics(
    model: torch.nn.Module,
    pretrained_model: torch.nn.Module,
    path: str,
    source_path: str,
    state: dict[str, torch.Tensor],
) -> None:
    """Preserve the contribution of each bias at its own composition level."""
    owner = model.atomic_model
    source_owner = pretrained_model.atomic_model
    target = model.get_submodule(path.removesuffix("."))
    source = pretrained_model.get_submodule(source_path.removesuffix("."))
    if source.get_type_map() != target.get_type_map():
        raise ValueError("Spin transfer requires aligned learned-part type maps.")

    def coefficient(root: torch.nn.Module, child: torch.nn.Module) -> float | None:
        if root is child:
            return 1.0
        weights = root.constant_weights()
        if weights is None:
            return None
        return next(
            w for sub, w in zip(root.models, weights, strict=True) if sub is child
        )

    def add_reference(
        child: torch.nn.Module, values: torch.Tensor, weight: float
    ) -> None:
        """Map the learned energy to active parent rows at its composition weight."""
        child_types = child.get_type_map()
        rows = [child_types.index(t) for t in owner.get_type_map()]
        mapped = values[rows]
        if child.atom_exclude_types:
            excluded = [
                i for i, row in enumerate(rows) if row in child.atom_exclude_types
            ]
            mapped[excluded] = 0.0
        energy = state["atomic_model.out_bias"][owner._get_bias_index("energy")]
        energy.add_(mapped.to(energy), alpha=weight)

    source_weight = coefficient(source_owner, source)
    if source_weight != coefficient(owner, target):
        raise ValueError(
            "Spin transfer requires equal learned-part composition weights."
        )
    for name in ("out_bias", "out_std"):
        state["atomic_model." + name] = getattr(source_owner, name).detach().clone()
    if target is not owner:
        if source is source_owner:
            state[path + "out_bias"] = torch.zeros_like(target.out_bias)
        else:
            for name in ("out_bias", "out_std"):
                state[path + name] = getattr(source, name).detach().clone()
    elif source is not source_owner:
        add_reference(source, source.out_bias[source._get_bias_index("energy")], 1.0)

    if target.fitting_net.vacuum_ref and not source.fitting_net.vacuum_ref:
        if source_weight is None:
            raise ValueError(
                "Enabling a vacuum reference requires a constant learned-part weight."
            )
        # A live target subtracts R(t) at every step. Collect the learned
        # part's entire isolated energy in the parent bias so the transfer
        # preserves the initial energy and the preset can replace it.
        probe = deepcopy(target).eval()
        probe.load_state_dict({k: state[path + k] for k in probe.state_dict()})
        probe.fitting_net.bias_atom_e.zero_()
        probe.fold_vacuum_reference()
        bias = state[path + "fitting_net.bias_atom_e"]
        isolated = bias - probe.fitting_net.bias_atom_e.to(bias)
        bias.zero_()
        if target is not owner:
            child_bias = state[path + "out_bias"][target._get_bias_index("energy")]
            isolated.add_(child_bias.to(isolated))
            child_bias.zero_()
        add_reference(target, isolated, source_weight)


def resolve_spin_calibration(
    models: Mapping[str, torch.nn.Module],
    rules: Mapping[str, FinetuneRuleItem],
    bindings: dict | None,
) -> set[str]:
    """Prefer inherited magnetic weights within a shared descriptor group.

    Spin-free branches share only the backbone. If every magnetic branch
    needs conversion, the ordinary sharing order also governs calibration.
    """
    fresh = {key for key, rule in rules.items() if rule.convert_to_native_spin}
    if not fresh or not bindings:
        return fresh
    for name, group in bindings.items():
        links = group["links"]
        magnetic = {
            link["model_key"]
            for link in links
            if link["shared_type"] == "descriptor"
            and link["shared_level"] == 0
            and isinstance(models[link["model_key"]], NativeSpinModelKind)
        }
        inherited = magnetic - fresh
        if inherited and magnetic & fresh:
            bindings[name] = {
                **group,
                "links": sorted(
                    links, key=lambda link: link["model_key"] not in inherited
                ),
            }
            fresh.difference_update(magnetic)
    return fresh


@torch.no_grad()
def compute_native_spin_input_stats(
    tasks: Iterable[tuple[torch.nn.Module, Callable[[], list[dict]], float]],
) -> None:
    """Calibrate each magnetic input once after spin-free weight transfer.

    Geometric input statistics remain those of the pretrained descriptor.
    DPA4C replicas share their output scales and spin module, but retain
    task-local pair exclusions and default charge states.

    Parameters
    ----------
    tasks
        Converted targets, their training samplers and task probabilities,
        in model order after binding the shared parameters.
    """
    groups: dict[int, list[tuple[DescrptDPA4C, list[dict], float]]] = {}
    for model, sample, probability in tasks:
        descriptor = model.get_descriptor()
        if not isinstance(descriptor, DescrptDPA4C):
            continue
        owner = model.atomic_model
        sampler = owner._make_wrapped_sampler(sample)
        if not hasattr(owner, "descriptor"):
            learned = model.get_submodule(_learned_part_path(model).removesuffix("."))
            sampler, _ = owner.child_stat_sampler(learned, sampler)
            sampler = learned._make_wrapped_sampler(sampler)
        groups.setdefault(id(descriptor.stddev), []).append(
            (descriptor, sampler(), probability)
        )
    for group in groups.values():
        DescrptDPA4C.calibrate_spin_stats(group)


@singledispatch
def _expanded_spin_state(
    descriptor: object,
    source: torch.nn.Module,
    target: torch.nn.Module,
    *,
    random_fitting: bool,
) -> dict[str, torch.Tensor]:
    """Expand state under the descriptor's native-spin layout contract."""
    raise ValueError(
        f"Spin-free transfer is not registered for {type(descriptor).__name__}."
    )


@_expanded_spin_state.register(DescrptDPA4)
def _expanded_dpa4_state(
    descriptor: object,
    source: torch.nn.Module,
    target: torch.nn.Module,
    *,
    random_fitting: bool,
) -> dict[str, torch.Tensor]:
    # The target uses the reflection-even part of each local SO(2) map.
    # SO(2) stores [A, B] per focus, whereas O(2) stores A alone. Projecting
    # a spin-free source preserves its allowed weights, but its energy can
    # change because reflection-odd couplings are outside the target space.
    expanded = {}
    source_state = source.state_dict()
    target_state = target.state_dict()
    for name, module in target.descriptor.named_modules():
        if not getattr(module, "parity", False):
            continue
        # Ordinary checkpoints retain their archived geometric constants.
        # Only spin conversion replaces parity-dependent constants by the
        # target's operators; they are not learned source parameters.
        for field in ("to_grid_mat", "from_grid_mat", "right_mult_proj"):
            key = f"descriptor.{name}.{field}"
            if key in source_state and key in target_state:
                expanded[key] = target_state[key].detach().clone()
        if not hasattr(module, "weight_m"):
            continue
        source_module = source.descriptor.get_submodule(name)
        for index, weight in enumerate(source_module.weight_m):
            target_weight = module.weight_m[index]
            if weight.shape == target_weight.shape:
                continue
            ni, folded = target_weight.shape
            nf = module.n_focus
            no = folded // nf
            _check_shape(name, (ni, nf * 2 * no), weight.shape)
            expanded[f"descriptor.{name}.weight_m.{index}"] = (
                weight.reshape(ni, nf, 2 * no)[:, :, :no]
                .reshape(ni, folded)
                .detach()
                .clone()
            )
    return expanded


@_expanded_spin_state.register(DescrptDPA4C)
def _expanded_dpa4c_state(
    descriptor: DescrptDPA4C,
    source: torch.nn.Module,
    target: torch.nn.Module,
    *,
    random_fitting: bool,
) -> dict[str, torch.Tensor]:
    if len(descriptor.attentions) != len(source.descriptor.attentions):
        raise ValueError("Spin transfer requires matching DPA4C block counts.")
    # The descriptor defines the insertion point before any fitting parameters.
    spin_slice = descriptor.spin_output_slice()
    start = spin_slice.start
    width = spin_slice.stop - start
    expanded = (
        {}
        if random_fitting
        else _expanded_fitting_input_state(
            source.fitting_net,
            target.fitting_net,
            start=start,
            width=width,
            zero_inserted=descriptor.has_additive_spin_energy(),
        )
    )
    source_state = source.state_dict()
    target_state = target.state_dict()
    for key in ("descriptor.mean", "descriptor.stddev"):
        expanded[key] = _insert_spin_block(
            key,
            source_state[key],
            target_state[key],
            axis=0,
            start=start,
            width=width,
        )
    # Each subsequent block reads the complete descriptor. Zero initial
    # weights on magnetic inputs preserve the geometric attention scores.
    for index in range(len(descriptor.attentions)):
        for projection in (
            "state_encoder.layers.0",
            "hidden_state",
            "null_mass",
        ):
            key = f"descriptor.attentions.{index}.{projection}.w"
            if key in source_state and key in target_state:
                expanded[key] = _insert_spin_block(
                    key,
                    source_state[key],
                    target_state[key],
                    axis=0,
                    start=start,
                    width=width,
                    zero_inserted=True,
                )
    # Only a fused FiLM head appends ordered spin scale and shift columns.
    if not descriptor.pair_film.decoupled_spin_head:
        last = len(descriptor.pair_film.network.layers) - 1
        key = f"descriptor.pair_film.network.layers.{last}.w"
        expanded[key] = _insert_spin_block(
            key,
            source_state[key],
            target_state[key],
            axis=1,
            start=source_state[key].shape[1],
            width=2 * descriptor.spin_channels,
        )
    return expanded


@singledispatch
def _fitting_input_projection(network: object) -> NativeLayer:
    """Return the affine layer that reads the fitting input."""
    raise ValueError(
        "Spin-free input expansion is not registered for fitting network "
        f"{type(network).__name__}."
    )


@_fitting_input_projection.register(FittingNet)
def _mlp_input_projection(network: FittingNet) -> NativeLayer:
    return network.layers[0]


@_fitting_input_projection.register(GLUFittingNet)
def _glu_input_projection(network: GLUFittingNet) -> NativeLayer:
    return network.hidden_layers[0] if network.hidden_layers else network.output_layer


def _expanded_fitting_input_state(
    source: torch.nn.Module,
    target: torch.nn.Module,
    *,
    start: int,
    width: int,
    zero_inserted: bool,
) -> dict[str, torch.Tensor]:
    """Expand fitting input projections without changing their residual semantics."""
    if source.nets.ndim != target.nets.ndim:
        raise ValueError("Spin-free transfer requires the same fitting type layout.")
    expanded: dict[int, torch.Tensor] = {}
    for index in range(target.nets.ntypes**target.nets.ndim):
        source_net, target_net = source.nets[index], target.nets[index]
        if type(source_net) is not type(target_net):
            raise ValueError(
                "Spin-free transfer requires matching fitting network types: "
                f"source={type(source_net).__name__}, "
                f"target={type(target_net).__name__}."
            )
        source_layer = _fitting_input_projection(source_net)
        target_layer = _fitting_input_projection(target_net)
        # NativeLayer derives its residual and timestep from the input/output
        # widths. An inserted input block changes an identity or duplicated
        # residual, which cannot in general be absorbed into the nonlinear
        # branch's weights. Reject that structural change before loading state.
        for layer in (source_layer, target_layer):
            if layer.resnet and layer.dim_out() in (
                layer.dim_in(),
                2 * layer.dim_in(),
            ):
                raise ValueError(
                    "Spin-free transfer cannot preserve the first fitting layer's "
                    "residual connection when its input expands from "
                    f"{source_layer.dim_in()} to {target_layer.dim_in()} "
                    f"with output width {target_layer.dim_out()}. "
                    "Use a compatible pretrained fitting architecture or select "
                    "finetune_head='RANDOM' to initialize a fresh fitting network."
                )
        expanded[id(target_layer)] = _insert_spin_block(
            f"fitting_net.nets[{index}].input_projection.w",
            source_layer.w,
            target_layer.w,
            axis=0,
            start=start,
            width=width,
            zero_inserted=zero_inserted,
        )
    # Network collections expose multiple state-dict paths for the same layer.
    # Every alias refers to the same expanded weight, computed once per network.
    return {
        f"fitting_net.{name}.w": expanded[id(module)]
        for name, module in target.named_modules(remove_duplicate=False)
        if id(module) in expanded
    }


def _validate_fitting_networks(
    source: torch.nn.Module, target: torch.nn.Module
) -> None:
    """Require complete fitting-network transfer, including frozen weights."""
    if type(source) is not type(target):
        raise ValueError(
            "Spin-free transfer requires matching fitting network types: "
            f"source={type(source).__name__}, target={type(target).__name__}."
        )
    # PT and pt_expt register their networks under these respective paths.
    # Root buffers hold output biases, statistics and runtime defaults, not
    # the learned network layout. Frozen network weights remain in state_dict.
    source_keys, target_keys = (
        {
            key
            for key in fitting.state_dict()
            if key.startswith(("filter_layers.", "nets."))
        }
        for fitting in (source, target)
    )
    if source_keys != target_keys:
        raise ValueError(
            "Spin-free transfer requires matching fitting network state keys: "
            f"source-only={sorted(source_keys - target_keys)}, "
            f"target-only={sorted(target_keys - source_keys)}. "
            "Use a compatible fitting architecture or select finetune_head='RANDOM'."
        )


def _check_shape(key: str, expected: tuple[int, ...], actual: tuple[int, ...]) -> None:
    if actual != expected:
        raise ValueError(
            f"Incompatible spin-free transfer for {key}: "
            f"expected target shape {tuple(expected)}, got {tuple(actual)}."
        )


def _insert_spin_block(
    key: str,
    source: torch.Tensor,
    target: torch.Tensor,
    *,
    axis: int,
    start: int,
    width: int,
    zero_inserted: bool = False,
) -> torch.Tensor:
    """Copy the source around an inserted block, retaining or zeroing its entries."""
    expected = list(source.shape)
    expected[axis] += width
    _check_shape(key, tuple(expected), target.shape)
    source = source.detach()
    result = target.detach().clone()
    result.narrow(axis, 0, start).copy_(source.narrow(axis, 0, start))
    if zero_inserted and width > 0:
        result.narrow(axis, start, width).zero_()
    tail = source.shape[axis] - start
    if tail > 0:
        result.narrow(axis, start + width, tail).copy_(source.narrow(axis, start, tail))
    return result
