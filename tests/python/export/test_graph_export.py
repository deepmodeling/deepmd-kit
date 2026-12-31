# SPDX-License-Identifier: LGPL-3.0-or-later
"""Physical derivatives and public keys of the exported graph."""

import pytest
import torch

from deepmd.dpmodel.neighbor.graph import (
    build_neighbor_graph,
)
from deepmd.execution.bindings.records import (
    serialize_model,
)
from deepmd.execution.programs.graph import (
    GraphInputs,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.export.graph import (
    trace_graph,
)
from deepmd.export.inputs import (
    graph_inputs,
)

from ...cases.seed import (
    GLOBAL_SEED,
)
from ..support.dpa1_graph import (
    dpa1_graph_model,
)
from .export_helpers import (
    graph_example,
    graph_from_sample,
    trace_model,
)


def _graph_inputs(model: torch.nn.Module) -> GraphInputs:
    rng = torch.Generator(device=env.DEVICE).manual_seed(GLOBAL_SEED)
    nloc = 6
    coord = (
        torch.rand(1, nloc, 3, dtype=torch.float64, device=env.DEVICE, generator=rng)
        * 3.0
    )
    atype = torch.tensor([[0, 1, 0, 1, 0, 1]], dtype=torch.int64, device=env.DEVICE)
    box = torch.eye(3, dtype=torch.float64, device=env.DEVICE).reshape(1, 9) * 20.0
    g = build_neighbor_graph(
        coord,
        atype,
        box,
        model.get_rcut(),
        canonicalize=True,
    )
    edge_mask = g.edge_mask.clone()
    assert bool(edge_mask[0])
    edge_mask[0] = False
    g.edge_mask = edge_mask
    return GraphInputs.from_graph(g, atype.reshape(-1), n_local=g.n_node)


def test_graph_export_aparam_flat_node_axis() -> None:
    """The flat aparam axis shares the node count, independent of frame count.

    The static width of two must remain distinct from the symbolic frame
    count in both single-node and multi-frame evaluation.
    """
    model = dpa1_graph_model(torch.device("cpu"), numb_aparam=2).eval()

    lower = trace_model(serialize_model(model, None), lower_kind="graph")
    loaded = lower.program.module()
    model.to(env.DEVICE)

    # nf=1, N=1 (single node: zero real edges, guard rows only) and a
    # multi-frame nf=3, N=15 system: both must pass the input guards and
    # match the eager graph lower.
    for nframes, nloc in ((1, 1), (3, 5)):
        inputs = graph_example(
            model,
            nframes=nframes,
            nloc=nloc,
            dtype=torch.float64,
            device=env.DEVICE,
        )
        named = inputs.named()
        # A single rank owns every node. Vary each atom's parameters separately.
        named["n_local"].copy_(named["n_node"])
        aparam = named["aparam"]
        aparam.copy_(
            torch.linspace(
                0.1, 0.9, aparam.numel(), dtype=aparam.dtype, device=aparam.device
            ).reshape_as(aparam)
        )
        out = loaded(*inputs.args)
        ref = graph_from_sample(inputs).evaluate(model, {})
        torch.testing.assert_close(out["energy"], ref["energy"], rtol=1e-10, atol=1e-10)
        aparam.add_(1.5)
        out_bump = loaded(*inputs.args)
        assert not torch.allclose(out_bump["energy"], out["energy"]), (
            f"aparam bump must change the energy (nf={nframes}, nloc={nloc})"
        )
    # A different number of local and total frame counts is never valid.
    inputs.add("n_local", named["n_local"][:-1])
    with pytest.raises(AssertionError, match="Guard failed"):
        loaded(*inputs.args)


def test_graph_export_rejects_false_canonical_claim() -> None:
    model = dpa1_graph_model(env.DEVICE).eval()
    invalid = _graph_inputs(model)
    invalid.graph.destination_order = invalid.graph.destination_order.flip(0)
    with pytest.raises(ValueError, match="destination_order"):
        trace_graph(model, graph_inputs(invalid))


@pytest.mark.parametrize("do_atomic_virial", [False, True])
def test_graph_export_public_keys(do_atomic_virial: bool) -> None:
    """The traced model translates internal derivatives to local physical outputs."""
    model = dpa1_graph_model(env.DEVICE).eval()
    physical = _graph_inputs(model)
    sample = graph_inputs(physical)
    gm = trace_graph(model, sample, do_atomic_virial=do_atomic_virial)
    out = gm(*sample.args)

    assert "atom_energy" in out and "energy" in out and "force" in out
    assert "virial" in out
    assert "extended_force" not in out and "extended_virial" not in out
    assert ("atom_virial" in out) == do_atomic_virial

    eager = physical.evaluate(
        model, {}, internal=True, do_atomic_virial=do_atomic_virial
    )
    torch.testing.assert_close(
        out["energy"], eager["energy_redu"], rtol=1e-10, atol=1e-10
    )
    torch.testing.assert_close(
        out["atom_energy"], eager["energy"], rtol=1e-10, atol=1e-10
    )
    torch.testing.assert_close(
        out["virial"], eager["energy_derv_c_redu"].squeeze(-2), rtol=1e-10, atol=1e-10
    )
    torch.testing.assert_close(
        out["force"], eager["energy_derv_r"].squeeze(-2), rtol=1e-10, atol=1e-10
    )
    if do_atomic_virial:
        torch.testing.assert_close(
            out["atom_virial"],
            eager["energy_derv_c"].squeeze(-2),
            rtol=1e-10,
            atol=1e-10,
        )
