# SPDX-License-Identifier: LGPL-3.0-or-later
"""Group rows by conditions and compare the routed projections to explicit sums."""

from collections.abc import (
    Iterator,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.descriptor.dpa4.equivariant.so3 import (
    ChannelLinear,
    FocusLinear,
    SO3Linear,
)
from deepmd.dpmodel.nn.experts.linear import (
    MAP_EXPERT_ATTRS,
    ExpertWeights,
    linear_with_experts,
)
from deepmd.dpmodel.nn.experts.routing import (
    RowLayout,
    UnitRoute,
    frame_states,
    layout_rows,
)
from deepmd.dpmodel.nn.layers.network import (
    NativeLayer,
)


@pytest.mark.parametrize(("static", "chunk"), [(False, 1), (False, 8), (True, 64)])
def test_row_layout_groups_rows(static: bool, chunk: int) -> None:
    rng = np.random.default_rng(3)
    for n_rows, n_groups in ((0, 4), (1, 4), (37, 5), (700, 3), (150, 400)):
        group = rng.integers(0, n_groups, size=n_rows)
        layout = RowLayout.build(group, n_groups, chunk=chunk, static=static)
        assert layout.chunk == chunk
        x = rng.normal(size=(n_rows, 3))
        rows = layout.to_chunks(x)
        n_chunks = layout.chunk_group.shape[0]
        assert rows.shape[0] == n_chunks * chunk
        np.testing.assert_array_equal(layout.from_chunks(rows), x)
        # Every padded row also runs through a network of its own group.
        assert set(layout.source.tolist()) <= set(range(n_rows))
        np.testing.assert_array_equal(
            group[layout.source], layout.chunk_group.repeat(chunk)
        )
        # Every row lies in a chunk of its own group.
        np.testing.assert_array_equal(
            layout.chunk_group[layout.position // chunk], group
        )
        assert len(set(layout.position.tolist())) == n_rows
        in_use = sum(
            -(-count // chunk) for count in np.bincount(group, minlength=n_groups)
        )
        if static:
            capacity = min(n_rows, (n_rows + (chunk - 1) * n_groups) // chunk)
            assert in_use <= n_chunks == capacity
            assert np.all(layout.chunk_group < n_groups)
        else:
            assert n_chunks == in_use


@pytest.mark.parametrize("n_frames", [1, 2, 6])
def test_frame_states_index_the_distinct_states(n_frames: int) -> None:
    charge_spin = np.array(
        [[0.0, 1.0], [1.0, 2.0], [0.0, 1.0], [-1.0, 2.0], [1.0, 2.0], [0.0, 3.0]]
    )[:n_frames]
    state, state_frame = frame_states(charge_spin)
    n_states = len({tuple(frame) for frame in charge_spin.tolist()})
    assert sorted(set(state.tolist())) == list(range(n_states))
    for first in range(len(charge_spin)):
        for second in range(len(charge_spin)):
            same = np.array_equal(charge_spin[first], charge_spin[second])
            assert (state[first] == state[second]) == same
    # The frame of a state has that state.
    np.testing.assert_array_equal(charge_spin[state_frame[state]], charge_spin)


def slot_route(
    layer: ExpertWeights,
    task: tuple[torch.Tensor, torch.Tensor | None],
    slot: torch.Tensor,
    n_slots: int,
    coeff: torch.Tensor | None = None,
) -> UnitRoute:
    """Route of one map for rows by their element slot, with the coefficients of every slot."""
    layout, chunk_slot, _ = layout_rows(slot, n_slots)
    return UnitRoute.build(
        [layer],
        [task],
        layout,
        chunk_slot,
        None if coeff is None else coeff[chunk_slot],
    )


def apply(layer: ExpertWeights, route: UnitRoute, x: torch.Tensor) -> torch.Tensor:
    """The map on rows ``x`` with the weights of a route."""
    return route.leave(layer(route.enter(x), route.map(0)))


class TestExpertMaps:
    """An expert map against the plain map of every row."""

    N_EXPERTS = 3
    N_ELEMENTS = 4

    @classmethod
    def maps(cls) -> list[tuple[ExpertWeights, tuple[int, ...]]]:
        common = {"precision": "float64", "seed": 3}
        experts = (cls.N_EXPERTS, cls.N_ELEMENTS)
        return [
            (
                linear_with_experts(
                    ChannelLinear, experts, in_channels=8, out_channels=6, **common
                ),
                (4, 8),
            ),
            (
                linear_with_experts(
                    FocusLinear,
                    experts,
                    in_channels=8,
                    out_channels=6,
                    n_focus=2,
                    **common,
                ),
                (2, 8),
            ),
            (
                linear_with_experts(
                    SO3Linear,
                    experts,
                    lmax=2,
                    in_channels=8,
                    out_channels=6,
                    n_focus=2,
                    mlp_bias=True,
                    **common,
                ),
                (9, 2, 8),
            ),
            (
                linear_with_experts(
                    NativeLayer,
                    experts,
                    8,
                    6,
                    activation_function="tanh",
                    resnet=True,
                    **common,
                ),
                (8,),
            ),
        ]

    @classmethod
    def randomized(
        cls, rng: np.random.Generator
    ) -> Iterator[
        tuple[ExpertWeights, tuple[int, ...], tuple[torch.Tensor, torch.Tensor | None]]
    ]:
        """Every map with random MoE weights and a random task increment."""
        for layer, shape in cls.maps():
            device = layer._plain_weight().device
            with torch.no_grad():
                for name in MAP_EXPERT_ATTRS:
                    value = getattr(layer, name)
                    if value is not None:
                        value.copy_(torch.from_numpy(rng.normal(0.0, 0.3, value.shape)))
            weight_shape, bias_shape = layer.task_shapes()
            task = (
                torch.as_tensor(rng.normal(0.0, 0.3, weight_shape), device=device),
                None
                if bias_shape is None
                else torch.as_tensor(rng.normal(0.0, 0.3, bias_shape), device=device),
            )
            yield layer, shape, task

    @staticmethod
    def zero_task(layer: ExpertWeights) -> tuple[torch.Tensor, torch.Tensor | None]:
        return (
            torch.zeros_like(layer._plain_weight()),
            torch.zeros_like(layer._plain_bias()) if layer.has_bias() else None,
        )

    def test_expert_record_shape(self) -> None:
        """An increment must have the same projection dimensions as its shared map."""
        for layer, _ in self.maps():
            record = layer.serialize()
            record["@variables"]["element_weight"] = np.zeros((self.N_ELEMENTS, 1, 1))
            with pytest.raises(ValueError, match="element_weight"):
                type(layer).deserialize(record)
            del record["@variables"]["element_weight"]
            with pytest.raises(ValueError, match="element_weight"):
                type(layer).deserialize(record)

    def test_expert_record_counts(self) -> None:
        for layer, _ in self.maps():
            record = layer.serialize()
            config = record.get("config", record)
            config["n_experts"] = -0.5
            with pytest.raises(ValueError, match="n_experts"):
                type(layer).deserialize(record)
            config["n_experts"] = 0
            with pytest.raises(ValueError, match="expert_weight"):
                type(layer).deserialize(record)

    def test_fresh_map_is_the_plain_map(self) -> None:
        rng = np.random.default_rng(0)
        n_slots = 1 + self.N_ELEMENTS
        for layer, shape in self.maps():
            device = layer._plain_weight().device
            x = torch.as_tensor(rng.normal(size=(11, *shape)), device=device)
            route = slot_route(
                layer,
                self.zero_task(layer),
                torch.as_tensor(rng.integers(0, n_slots, size=11), device=device),
                n_slots,
                torch.as_tensor(
                    rng.dirichlet(np.ones(self.N_EXPERTS), size=n_slots), device=device
                ),
            )
            plain = layer.PLAIN.deserialize(layer.PLAIN.serialize(layer))
            torch.testing.assert_close(
                apply(layer, route, x), plain(x), rtol=1e-12, atol=1e-12
            )
            # Rows that share one set of weights need no layout.
            single = UnitRoute.build(
                [layer],
                [self.zero_task(layer)],
                chunk_coeff=x.new_ones((1, self.N_EXPERTS)),
            )
            torch.testing.assert_close(
                apply(layer, single, x), plain(x), rtol=1e-12, atol=1e-12
            )

    def test_rows_take_the_weights_of_their_conditions(self) -> None:
        rng = np.random.default_rng(1)
        n_rows = 150
        n_slots = 1 + self.N_ELEMENTS
        for layer, shape, task in self.randomized(rng):
            device = layer._plain_weight().device
            x = torch.as_tensor(rng.normal(size=(n_rows, *shape)), device=device)
            coeff = torch.as_tensor(
                rng.dirichlet(np.ones(self.N_EXPERTS), size=n_slots), device=device
            )
            slot = torch.as_tensor(rng.permutation(n_rows) % n_slots, device=device)
            out = apply(layer, slot_route(layer, task, slot, n_slots, coeff), x)
            for index in range(n_slots):
                plain = layer.PLAIN.deserialize(layer.PLAIN.serialize(layer))
                names = (
                    ("w", "b") if isinstance(plain, NativeLayer) else ("weight", "bias")
                )
                for name, kind, increment in zip(
                    names, ("weight", "bias"), task, strict=True
                ):
                    if increment is None:
                        continue
                    value = getattr(plain, name) + increment
                    if index:
                        value += getattr(layer, "element_" + kind)[index - 1]
                    value += torch.tensordot(
                        coeff[index], getattr(layer, "expert_" + kind), dims=1
                    )
                    with torch.no_grad():
                        getattr(plain, name).copy_(value)
                rows = slot == index
                torch.testing.assert_close(
                    out[rows], plain(x[rows]), rtol=1e-12, atol=1e-12
                )
                if index == 0:
                    merged = layer.merge(task, coeff.cpu().numpy(), [])
                    assert type(merged) is layer.PLAIN
                    torch.testing.assert_close(
                        merged(x[rows]), plain(x[rows]), rtol=1e-12, atol=1e-12
                    )

    def test_serialization_round_trip(self) -> None:
        rng = np.random.default_rng(2)
        for layer, _, _ in self.randomized(rng):
            restored = type(layer).deserialize(layer.serialize())
            for name in MAP_EXPERT_ATTRS:
                value = getattr(layer, name)
                if value is not None:
                    torch.testing.assert_close(
                        getattr(restored, name), value, rtol=0, atol=0
                    )
