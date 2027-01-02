# SPDX-License-Identifier: LGPL-3.0-or-later
"""Transfer spin-free weights and calibrate native-spin inputs."""

from collections.abc import (
    Callable,
    Iterable,
)
from copy import (
    deepcopy,
)
from functools import (
    singledispatch,
)

import torch

from deepmd.dpmodel.descriptor.dpa4.network.descriptor import (
    DescrptDPA4,
)
from deepmd.dpmodel.descriptor.dpa4c.network.descriptor import (
    DescrptDPA4C,
)
from deepmd.dpmodel.fitting.heads.dpa4_energy import (
    GLUFittingNet,
)
from deepmd.dpmodel.nn.experts.linear import (
    is_expert_parameter,
)
from deepmd.dpmodel.nn.layers.network import (
    residual_copies,
)
from deepmd.train.prepare.weights import (
    check_expert_layout,
    iter_finetune_weights,
    learned_parts,
)


@torch.no_grad()
def get_native_spin_finetune_state(
    model: torch.nn.Module,
    pretrained_model: torch.nn.Module,
    *,
    random_fitting: bool = False,
) -> dict[str, torch.Tensor]:
    """Build native-spin state from a spin-free learned atomic model.

    DPA4 and DPA4C retain the target output statistics and fitting bias.
    Type maps must agree. Learned parts match independently of analytical
    bridging. Projecting a general SO(3) source onto spatially even operators
    removes reflection-odd couplings and can change the geometric energy.

    Extensions with additive magnetic energy preserve the source output
    statistics and fitting bias when transferring the fitting network.
    Their magnetic routes initially contribute zero to the source energy.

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
    targets = learned_parts(model)
    sources = learned_parts(pretrained_model)
    if len(targets) != 1 or len(sources) != 1:
        raise ValueError(
            "Spin-free transfer requires one learned atomic model in each model."
        )
    if model.get_type_map() != pretrained_model.get_type_map():
        raise ValueError("Spin-free transfer requires aligned type maps.")
    path, learned = next(iter(targets.items()))
    original = source = next(iter(sources.values()))
    if source.get_type_map() != learned.get_type_map():
        raise ValueError("Spin transfer requires aligned learned-part type maps.")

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

    check_expert_layout(learned, source, path, fresh_fitting=random_fitting)
    if not random_fitting:
        _validate_fitting_networks(source.fitting_net, learned.fitting_net)
    expanded = _expanded_spin_state(
        descriptor, source, learned, random_fitting=random_fitting
    )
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
    for key, value in iter_finetune_weights(source.state_dict(), target=learned):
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
        _transfer_output_statistics(
            model.atomic_model,
            pretrained_model.atomic_model,
            learned,
            original,
            path,
            state,
        )
    return state


def _transfer_output_statistics(
    owner: torch.nn.Module,
    source_owner: torch.nn.Module,
    target: torch.nn.Module,
    source: torch.nn.Module,
    path: str,
    state: dict[str, torch.Tensor],
) -> None:
    """Preserve the contribution of each bias at its own composition level."""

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
        energy = state["atomic_model.out_bias"][owner.bias_keys.index("energy")]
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
        add_reference(source, source.out_bias[source.bias_keys.index("energy")], 1.0)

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
            child_bias = state[path + "out_bias"][target.bias_keys.index("energy")]
            isolated.add_(child_bias.to(isolated))
            child_bias.zero_()
        add_reference(target, isolated, source_weight)


@torch.no_grad()
def compute_native_spin_input_stats(
    tasks: Iterable[tuple[torch.nn.Module, Callable[[], list[dict]], float]],
) -> None:
    """Calibrate each magnetic input once after spin-free weight transfer.

    Geometric input statistics remain those of the pretrained descriptor.
    DPA4C tasks with a shared spin reference contribute to the same
    estimate while retaining their own output scales and pair exclusions.

    Parameters
    ----------
    tasks
        Converted targets, their training samplers and task probabilities,
        in model order after binding the shared parameters.
    """
    groups: dict[int, list[tuple[DescrptDPA4C, list[dict], float]]] = {}
    for model, sample, probability in tasks:
        descriptor = model.get_descriptor()
        if not isinstance(descriptor, DescrptDPA4C) or descriptor.spin is None:
            continue
        (learned,) = learned_parts(model).values()
        sampler = model.atomic_model.prepare_stat_sampler(sample, learned)
        groups.setdefault(id(descriptor.spin.spin_reference), []).append(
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
    descriptor: DescrptDPA4,
    source: torch.nn.Module,
    target: torch.nn.Module,
    *,
    random_fitting: bool,
) -> dict[str, torch.Tensor]:
    descriptor.validate_spin_transfer(source.descriptor)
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
            key = f"descriptor.{name}.weight_m.{index}"
            _check_shape(key, (ni, nf * 2 * no), weight.shape, side="source")
            expanded[key] = (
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
    expanded: dict[torch.Tensor, torch.Tensor] = {}
    for index in range(target.nets.ntypes**target.nets.ndim):
        target_weights = target.input_weights(index)
        for name, value in source.input_weights(index).items():
            weight = target_weights[name]
            expanded[weight] = _insert_spin_block(
                f"fitting_net.nets[{index}].input_projection.{name}",
                value,
                weight,
                axis=-2,
                start=start,
                width=width,
                zero_inserted=zero_inserted,
            )
        source_net = source.nets[index]
        if isinstance(source_net, GLUFittingNet) and source_net.case_film is not None:
            expanded.update(
                target.nets[index].case_film.expanded_input_weights(
                    source_net.case_film, slice(start, start + width)
                )
            )
    # Preserve every alias of an input weight, including frozen layers
    # whose weights are registered as buffers.
    return {
        f"fitting_net.{name}": expanded[weight]
        for name, weight in target.state_dict(keep_vars=True).items()
        if weight in expanded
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
    # Identity and duplicated residuals depend on the input width. Changing
    # them cannot in general be absorbed into the nonlinear branch.
    if source.dim_descrpt != target.dim_descrpt:
        for fitting in (source, target):
            layer = fitting.input_projection(0)
            if layer.resnet and residual_copies(*layer.w.shape):
                raise ValueError(
                    "Spin-free transfer cannot preserve the first fitting layer's "
                    f"residual connection with input width {layer.dim_in()} "
                    f"and output width {layer.dim_out()}. "
                    "Use a compatible pretrained fitting architecture or a fresh readout."
                )
    # Expert task increments and the router belong to the fitting, outside
    # the network collection. Frozen weights also define the network layout.
    source_keys, target_keys = (
        {
            key
            for key in fitting.state_dict()
            if key.startswith("nets.") or is_expert_parameter(key)
        }
        for fitting in (source, target)
    )
    if not source.has_experts() and target.has_experts():
        # A plain network initializes the shared maps of an expert fitting.
        # The target's task, element and expert increments start at zero.
        target_keys = {key for key in target_keys if not is_expert_parameter(key)}
    if source_keys != target_keys:
        raise ValueError(
            "Spin-free transfer requires matching fitting network state keys: "
            f"source-only={sorted(source_keys - target_keys)}, "
            f"target-only={sorted(target_keys - source_keys)}. "
            "Use a compatible fitting architecture or a fresh readout."
        )
    for name in ("neuron", "numb_fparam", "numb_aparam", "dim_case_embd"):
        old, new = getattr(source, name), getattr(target, name)
        if old != new:
            raise ValueError(
                f"Incompatible spin-free transfer for fitting_net.{name}. "
                f"Expected {old}, got {new}."
            )


def _check_shape(
    key: str,
    expected: tuple[int, ...],
    actual: tuple[int, ...],
    *,
    side: str = "target",
) -> None:
    if actual != expected:
        raise ValueError(
            f"Incompatible spin-free transfer for {key}. "
            f"Expected {side} shape {tuple(expected)}, got {tuple(actual)}."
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
