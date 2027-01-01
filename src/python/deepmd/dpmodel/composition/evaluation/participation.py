# SPDX-License-Identifier: LGPL-3.0-or-later
"""Model paths for supervised values, responses and element-indexed parameters."""

from __future__ import (
    annotations,
)

from dataclasses import (
    dataclass,
    replace,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.dpmodel.composition.terms.learned import (
    DPAtomicModel,
)
from deepmd.dpmodel.composition.terms.linear import (
    LinearEnergyAtomicModel,
)
from deepmd.dpmodel.composition.terms.switch import (
    DPZBLLinearEnergyAtomicModel,
)
from deepmd.dpmodel.elements.type_map import (
    source_rows_for_target_types,
)
from deepmd.dpmodel.neighbor.local.virtual_sites import (
    site_selection,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

    from deepmd.dpmodel.composition.terms.site import (
        BaseAtomicModel,
    )
    from deepmd.dpmodel.descriptor.representation.backbone import (
        BaseDescriptor,
    )
    from deepmd.dpmodel.neighbor.local.graph import (
        NeighborGraph,
    )
    from deepmd.tensors.array_api import (
        Array,
    )


def response_graphs(
    descriptor: BaseDescriptor, graph: NeighborGraph, *, paired: bool
) -> Iterator[tuple[BaseDescriptor, NeighborGraph]]:
    """Select child edges by site distance while preserving physical image shifts."""
    if not paired:
        yield from descriptor.leaf_graphs(graph)
        return
    selection = graph.selection
    assert selection is not None
    sites = replace(site_selection(graph), strain_vectors=selection.displacements)
    for leaf, child in descriptor.leaf_graphs(replace(graph, selection=sites)):
        rows = child.selection
        assert rows is not None
        physical = replace(rows, displacements=rows.strain_vectors, strain_vectors=None)
        yield leaf, replace(child, selection=physical)


def learned_neighborhoods(
    model: BaseAtomicModel,
    graph: NeighborGraph,
    types: Array,
    enabled: Array | None = None,
    switches: tuple[tuple[NeighborGraph, Array], ...] = (),
) -> Iterator[
    tuple[NeighborGraph, Array, Array | None, tuple[tuple[NeighborGraph, Array], ...]]
]:
    """Trace child neighborhoods and the support of each variable coefficient.

    The derivative of a product reads the child value wherever at least
    one factor varies and all factors are active. Constant zero factors
    are excluded statically by learned_contributors.
    """
    if isinstance(model, DPAtomicModel):
        yield model._with_query_vacancies(graph), types, enabled, switches
    elif isinstance(model, LinearEnergyAtomicModel):
        inputs = model._child_inputs(graph, types, range(len(model.models)))
        if isinstance(model, DPZBLLinearEnergyAtomicModel):
            sigma = model._graph_switch_distance(inputs)
            active = sigma > model.sw_rmin
            varying = sigma < model.sw_rmax
            enabled = active if enabled is None else enabled & active
            switch_graph, _ = inputs[model._switch_index()]
            switches = (*switches, (switch_graph, varying))
        for child, (subgraph, nodes) in zip(model.models, inputs, strict=True):
            yield from learned_neighborhoods(child, subgraph, nodes, enabled, switches)


def learned_contributors(
    model: BaseAtomicModel,
) -> Iterator[tuple[DPAtomicModel, set[str], bool]]:
    """Yield each learned term, its allowed elements and any variable coefficient."""
    names = model.get_type_map()
    selected = model.contributing_types()
    included = set(names) if selected is None else {names[i] for i in selected}
    if isinstance(model, DPAtomicModel):
        yield model, included, False
    elif isinstance(model, LinearEnergyAtomicModel):
        weights = model.constant_weights()
        for index, child in enumerate(model.models):
            allowed = included if weights is None or weights[index] else set()
            for term, elements, variable in learned_contributors(child):
                yield term, elements & allowed, variable or weights is None


@dataclass(frozen=True)
class ParameterPath:
    """Element support for a local value, its response and a frame interaction."""

    parameter: Array
    values: set[str]
    responses: set[str]
    interaction: set[str]
    block: tuple[BaseDescriptor, int] | None = None


def parameter_paths(
    term: DPAtomicModel,
    included: set[str],
) -> Iterator[ParameterPath]:
    """Declare each use separately so shared parameters retain every route."""
    names = term.get_type_map()
    declared = set()
    for component in (*term.descriptor.iter_leaf_descriptors(), term.fitting_net):
        # The interaction reads descriptors directly, independently of the
        # short-range energy fitting and its additive constants.
        descriptor = component is not term.fitting_net
        shared = term.has_long_range() and descriptor
        conditional = set()
        if descriptor:
            blocks = component._parameter_blocks()
            for index, (parameters, enabled) in enumerate(blocks):
                active = included if enabled else set()
                for parameter in parameters:
                    conditional.add(parameter)
                    yield ParameterPath(
                        parameter,
                        active,
                        active,
                        active if shared else set(),
                        (component, index),
                    )
        for parameter, values, responses in component.parameter_types():
            conditional.add(parameter)
            direct = {names[i] for i in values} & included
            response = {names[i] for i in responses} & included
            interaction = direct if shared else set()
            yield ParameterPath(parameter, direct, response, interaction)
        declared.update(conditional)
        for parameter in component.parameters():
            declared.add(parameter)
            if parameter not in conditional:
                yield ParameterPath(
                    parameter, included, included, included if shared else set()
                )
    if term.long_range is not None:
        cancelled = term.long_range._cancelled_parameters()
        for parameter in term.long_range.parameters():
            declared.add(parameter)
            active = set() if parameter in cancelled else included
            yield ParameterPath(parameter, set(), set(), active)
    for parameter in term.parameters():
        if parameter not in declared:
            yield ParameterPath(parameter, included, included, set())


@dataclass(frozen=True)
class ElementBank:
    """Element increments sharing a slot mapping and a per-frame MAT decision."""

    parameters: list[Any]
    slots: list[int]
    term: int
    mat_prob: float
    propagated: list[tuple[list[Any], tuple[float, ...]]]
    leaf: int
    edge_radius: float | None = None


def condition_banks(
    model: Any,
) -> Iterator[tuple[int, int, int, Array, tuple[int, ...]]]:
    """Identify frame columns and map parent types to isolated reference states."""
    names = model.atomic_model.get_type_map()
    for index, (term, _, _) in enumerate(learned_contributors(model.atomic_model)):
        for branch, leaf in enumerate(term.descriptor.iter_leaf_descriptors()):
            for column, table in enumerate(leaf.condition_tables()):
                order = source_rows_for_target_types(term.get_type_map(), names)
                yield index, branch, column, table, tuple(order)


def element_banks(model: Any) -> list[ElementBank]:
    """Return each component's banks and slots in the parent model's type order.

    Only the slot indices change order. Bank rows retain their slot order.
    Extra types in a child have no physical rows in the parent input.
    """
    # The backbone consumes both real and virtual types in a paired graph.
    type_map = model.atomic_model.get_type_map()
    found = []
    for term, (atomic_model, _, _) in enumerate(
        learned_contributors(model.atomic_model)
    ):
        own = atomic_model.get_type_map()
        order = source_rows_for_target_types(own, type_map)
        components = (
            *atomic_model.descriptor.iter_leaf_descriptors(),
            atomic_model.fitting_net,
        )
        for leaf, component in enumerate(components):
            if component is not atomic_model.fitting_net:
                for table, radii, edge_radius in component.table_dependencies():
                    found.append(
                        ElementBank(
                            [table],
                            [index + 1 for index in order],
                            term,
                            0.0,
                            [([table], radii)],
                            leaf,
                            edge_radius,
                        )
                    )
            banks, slots = component.element_banks()
            if not banks:
                continue
            paths = component.propagated_element_banks()
            mapped = [slots[index] if index >= 0 else 0 for index in order]
            found.append(
                ElementBank(
                    banks,
                    mapped,
                    term,
                    component.moe["mat_prob"],
                    paths,
                    leaf,
                )
            )
    return found
