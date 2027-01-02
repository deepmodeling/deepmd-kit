# SPDX-License-Identifier: LGPL-3.0-or-later
"""Query neighborhoods with vacant, type-dependent embedding slots."""

import pytest


def test_query_vacancies() -> None:
    """A partial or empty query row must be independent of source atom order."""
    import torch

    from deepmd.dpmodel import (
        build,
    )
    from deepmd.execution.geometry.frames import (
        forward_graph,
    )

    model = build(
        {
            "type_map": ["O", "H", "X"],
            "descriptor": {
                "type": "dpa1",
                "rcut": 2.5,
                "rcut_smth": 1.5,
                "sel": 4,
                "neuron": [4],
                "axis_neuron": 2,
                "attn": 4,
                "attn_layer": 1,
                "precision": "float64",
                "seed": 7,
            },
            "fitting_net": {
                "type": "density",
                "neuron": [4],
                "precision": "float64",
                "seed": 17,
            },
        }
    ).eval()
    assert model.get_descriptor().uses_ranked_neighbors()
    with pytest.raises(ValueError, match="full neighborhood"):
        model.restore_neighborhood(bounded=False)
    device = next(model.parameters()).device
    coord = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float64, device=device
    )
    inputs = {
        "coord": torch.stack((coord, coord.flip(0))),
        "atype": torch.tensor([[0, 1], [1, 0]], device=device),
        "grid": torch.tensor(
            [[0.25, 0.0, 0.0], [4.0, 0.0, 0.0]], dtype=coord.dtype, device=device
        ).expand(2, -1, -1),
    }
    sample = {**inputs, "coord": inputs["coord"].long()}
    sample["box"] = (10 * torch.eye(3, device=device)).expand(2, -1, -1)
    model.compute_or_load_stat(lambda: [sample])
    density = forward_graph(model, **inputs)["density"]
    torch.testing.assert_close(density[0], density[1], rtol=0, atol=1e-11)

    # Integral atom positions preserve the query locations and their gradients.
    grid = inputs["grid"].clone().requires_grad_()
    integer = forward_graph(
        model, **{**inputs, "coord": inputs["coord"].long(), "grid": grid}
    )
    torch.testing.assert_close(integer["density"], density, rtol=0, atol=1e-11)
    (grad,) = torch.autograd.grad(integer["density"].sum(), grid)
    assert torch.isfinite(grad).all() and grad[:, 0].abs().sum() > 0

    # An isolated query has the same environment as an isolated X center.
    isolated = model.atomic_model.vacuum_descriptor()[-1:]
    query = inputs["atype"].new_tensor([model.get_ntypes() - 1])
    expected = model.get_fitting_net().call_graph(isolated, query)["density"]
    torch.testing.assert_close(density[0, 1:], expected, rtol=0, atol=1e-11)

    with pytest.raises(ValueError, match="reserved grid type"):
        model.change_type_map(["X", "O", "H"])
    assert model.get_type_map() == ["O", "H", "X"]
    restored = type(model).deserialize(model.serialize()).to(device).eval()
    torch.testing.assert_close(
        forward_graph(restored, **inputs)["density"], density, rtol=0, atol=1e-11
    )

    from deepmd import (
        execution,
    )
    from deepmd.atomistic.frames import (
        AtomicFrames,
    )

    # The same two points belong to both frames, even when P equals F.
    positions = inputs["coord"].clone()
    positions[1, :, 0] += 2.0
    request = execution.Request(outputs=("density",))
    target = execution.Target(device)
    direct = execution.bind(model, request, target)
    for indices in ([0, 1], [1, 0, 1]):
        points = grid[0, indices]
        explicit = AtomicFrames(
            positions, inputs["atype"], conditions={"grid": points.expand(2, -1, -1)}
        )
        shared = AtomicFrames(positions, inputs["atype"], conditions={"grid": points})
        reference = direct(explicit)["density"]
        assert reference.shape == (2, len(indices))
        for method in (None, "dense", "auto"):
            evaluate = execution.bind(model, request, target, graph_method=method)
            result = evaluate(shared)
            torch.testing.assert_close(result["density"], reference)
            torch.testing.assert_close(
                result.valid("density"), torch.ones_like(reference, dtype=torch.bool)
            )

    for method in ("dense", "auto", None):
        evaluate = execution.bind(model, request, target, graph_method=method)
        invalid = points.detach().clone()
        invalid[0, 0] = torch.nan
        with pytest.raises(ValueError, match="finite grid"):
            evaluate(
                AtomicFrames(positions, inputs["atype"], conditions={"grid": invalid})
            )
        reserved = inputs["atype"].clone()
        reserved[0, 0] = model.get_ntypes() - 1
        with pytest.raises(ValueError, match="reserved for queries"):
            evaluate(AtomicFrames(positions, reserved, conditions={"grid": points}))
