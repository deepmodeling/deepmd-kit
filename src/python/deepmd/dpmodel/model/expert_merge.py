# SPDX-License-Identifier: LGPL-3.0-or-later
"""Model-level operations on a mixture of experts (MoE).

Each descriptor and fitting network declares its own merge operation and
the options needed to reconstruct the merged component. Apply these
declarations in the order of the learned terms of the atomic model.
"""

from __future__ import (
    annotations,
)

from copy import (
    deepcopy,
)
from dataclasses import (
    dataclass,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.dpmodel.atomic_model.linear_atomic_model import (
    learned_atomic_models,
    learned_contributors,
)
from deepmd.dpmodel.descriptor.hybrid import (
    DescrptHybrid,
)
from deepmd.dpmodel.elements.type_map import (
    source_rows_for_target_types,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.atomic_model.dp_atomic_model import (
        DPAtomicModel,
    )
    from deepmd.dpmodel.nn.expert_route import (
        ExpertScenario,
    )
    from deepmd.dpmodel.registry import (
        AtomicComponent,
    )


def expert_atomic_models(model: Any) -> list[DPAtomicModel]:
    """Return learned terms with expert weights in model order."""
    return [
        atomic_model
        for atomic_model in learned_atomic_models(model.atomic_model)
        if atomic_model.has_experts()
    ]


def has_expert_router(model: Any) -> bool:
    """Whether any learned term uses a router."""
    return any(
        atomic_model.has_expert_router()
        for atomic_model in learned_atomic_models(model.atomic_model)
    )


def branch_local_parameters(model: Any) -> list[Any]:
    """Return branch-local parameters in descriptor then fitting order."""
    return [
        parameter
        for atomic_model in learned_atomic_models(model.atomic_model)
        for component in (atomic_model.descriptor, atomic_model.fitting_net)
        for parameter in component.branch_local_parameters()
    ]


@dataclass(frozen=True)
class ElementBank:
    """Element increments sharing a slot mapping and a per-frame MAT decision."""

    parameters: list[Any]
    slots: list[int]
    term: int
    mat_prob: float
    propagated: list[tuple[list[Any], tuple[float, ...]]]
    exclusions: Any | None
    frame_wide: bool
    centers: tuple[bool, ...]


def element_banks(model: Any) -> list[ElementBank]:
    """Return each component's banks and slots in the parent model's type order.

    Only the slot indices change order. Bank rows retain their slot order.
    Extra types in a child have no physical rows in the parent input.
    """
    type_map = model.get_type_map()
    found = []
    for term, (atomic_model, included, _) in enumerate(
        learned_contributors(model.atomic_model)
    ):
        own = atomic_model.get_type_map()
        order = source_rows_for_target_types(own, type_map)
        for component in (
            *atomic_model.descriptor.iter_leaf_descriptors(),
            atomic_model.fitting_net,
        ):
            banks, slots = component.element_banks()
            if not banks:
                continue
            # A long-range interaction can mix the descriptor outputs of
            # distinct centers even after the final local readout.
            frame_wide = (
                component is not atomic_model.fitting_net
                and atomic_model.has_long_range()
            )
            paths = [] if frame_wide else component.propagated_element_banks()
            mapped = [slots[index] if index >= 0 else 0 for index in order]
            centers = tuple(name in included for name in type_map)
            found.append(
                ElementBank(
                    banks,
                    mapped,
                    term,
                    component.moe["mat_prob"],
                    paths,
                    component.emask if paths else None,
                    frame_wide,
                    centers,
                )
            )
    return found


def check_slot_elements(
    target: AtomicComponent, source: AtomicComponent, path: str
) -> None:
    """Verify the slot order of a component pair selected for weight transfer."""
    if isinstance(target, DescrptHybrid) and isinstance(source, DescrptHybrid):
        for index, (child, src) in enumerate(
            zip(target.descrpt_list, source.descrpt_list, strict=False)
        ):
            check_slot_elements(child, src, f"{path}.descrpt_list.{index}")
        return
    if isinstance(target, DescrptHybrid) or isinstance(source, DescrptHybrid):
        return
    ours, theirs = target.slot_elements(), source.slot_elements()
    if ours is not None and theirs is not None and ours != theirs:
        raise ValueError(
            f"{path}: the pretrained element weights belong to {theirs}, "
            f"in this order, but the target uses {ours}. "
            "Set moe.element to the pretrained list."
        )


def merge_experts(model: Any, scenario: ExpertScenario) -> None:
    """
    Merge the experts of an MoE model for one scenario, in place.

    Prepare all descriptor and fitting replacements before changing any
    learned term. Invalid scenarios leave the model unchanged.

    Parameters
    ----------
    model
        dpmodel MoE model.
    scenario
        The charge/spin state of the frames and the elements that keep their
        own weights.

    Raises
    ------
    ValueError
        If the model lacks expert weights or the requested frame state
        or element selection is incompatible with a component.
    """
    atomic_models = learned_atomic_models(model.atomic_model)
    if not any(term.has_experts() for term in atomic_models):
        raise ValueError("the model has no MoE to merge")
    if any(term.descriptor.router_reads_state() for term in atomic_models):
        scenario = scenario.with_frame_state(model)
    elif scenario.charge_spin is not None:
        raise ValueError(
            "No descriptor router uses charge or spin multiplicity. Omit the charge/spin state."
        )
    merged = [
        (
            term.descriptor.merge_experts(scenario),
            term.fitting_net.merge_experts(scenario),
        )
        for term in atomic_models
    ]
    if scenario.elements and not any(
        component.has_experts() for pair in merged for component in pair
    ):
        raise ValueError(
            "the model has no weights of elements to keep; merge it without "
            "naming elements"
        )
    for atomic_model, (descriptor, fitting) in zip(atomic_models, merged, strict=True):
        atomic_model.descriptor = descriptor
        atomic_model.fitting_net = fitting
    if scenario.charge_spin is not None:
        model.fixed_charge_spin = tuple(scenario.charge_spin)


def _update_component_params(component_params: dict[str, Any], component: Any) -> None:
    """Update component construction parameters after merging experts."""
    if isinstance(component, DescrptHybrid):
        children = component_params.get("list")
        if not isinstance(children, list) or len(children) != len(
            component.descrpt_list
        ):
            raise NotImplementedError(
                "the parameters of a merged hybrid descriptor require a "
                "matching 'list' entry"
            )
        for child_params, child in zip(children, component.descrpt_list, strict=True):
            _update_component_params(child_params, child)
        return
    for option, value in component.expert_options().items():
        if value is None:
            component_params.pop(option, None)
        else:
            component_params[option] = deepcopy(value)
    if (
        getattr(component, "has_chg_spin_ebd", None) is not None
        and component.has_chg_spin_ebd()
    ):
        component_params["default_chg_spin"] = component.get_default_chg_spin()


def merged_model_params(params: dict[str, Any], model: Any) -> dict[str, Any]:
    """
    Derive the merged model's construction parameters.

    Each component provides its expert options. Each descriptor also
    supplies its default charge and spin multiplicity after merging.

    Parameters
    ----------
    params : dict
        Parameters of the MoE model.
    model
        The merged dpmodel model.

    Returns
    -------
    dict
        The parameters of the merged model.

    Raises
    ------
    NotImplementedError
        If the model is not built from one top-level descriptor and fitting.
    """
    atomic_models = learned_atomic_models(model.atomic_model)
    if len(atomic_models) != 1 or not {"descriptor", "fitting_net"} <= set(params):
        raise NotImplementedError(
            "the parameters of a merged model are derived for standard and "
            "bridged models with one top-level descriptor and fitting"
        )
    (atomic_model,) = atomic_models
    params = deepcopy(params)
    _update_component_params(params["descriptor"], atomic_model.descriptor)
    _update_component_params(params["fitting_net"], atomic_model.fitting_net)
    # The preset retains each element's reference condition even when the
    # merge changes the default charge and spin multiplicity for inference.
    params["preset_out_bias"] = deepcopy(atomic_model.preset_out_bias)
    return params
