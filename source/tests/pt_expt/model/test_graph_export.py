# SPDX-License-Identifier: LGPL-3.0-or-later
"""Physical derivatives and public keys of the exported graph."""

import pytest
import torch

from deepmd.dpmodel.neighbor.graph import (
    build_neighbor_graph,
)
from deepmd.pt_expt.descriptor.dpa1 import (
    DescrptDPA1,
)
from deepmd.pt_expt.execution.graph import (
    GraphInputs,
)
from deepmd.pt_expt.export.graph import (
    trace_graph,
)
from deepmd.pt_expt.export.inputs import (
    graph_inputs,
)
from deepmd.pt_expt.fitting import (
    InvarFitting,
)
from deepmd.pt_expt.model import (
    EnergyModel,
)
from deepmd.pt_expt.runtime import (
    env,
)

from ...seed import (
    GLOBAL_SEED,
)
from ..export_helpers import (
    graph_example,
    trace_model,
)

_RCUT, _NT = 4.0, 2


def _model(numb_aparam=0):
    ds = DescrptDPA1(
        _RCUT,
        0.5,
        20,
        _NT,
        neuron=[3, 6],
        axis_neuron=2,
        attn_layer=0,
        precision="float64",
        seed=GLOBAL_SEED,
    ).to(env.DEVICE)
    ft = InvarFitting(
        "energy",
        _NT,
        ds.get_dim_out(),
        1,
        mixed_types=ds.mixed_types(),
        numb_aparam=numb_aparam,
        precision="float64",
        seed=GLOBAL_SEED,
    ).to(env.DEVICE)
    return EnergyModel(ds, ft, type_map=["A", "B"]).to(env.DEVICE)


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
    return GraphInputs.from_graph(g, atype.reshape(-1), n_local=g.n_node)._replace(
        edge_mask=edge_mask
    )


@pytest.mark.parametrize("training", [False, True])
def test_graph_forward_aparam_flattened_frames(training):
    """Flattened training aparam must match the canonical per-atom layout."""
    model = _model(numb_aparam=2).train(training)
    model.neighbor_graph_method = "dense"
    nframes, nloc, nda = 2, 3, 2
    rng = torch.Generator(device=env.DEVICE).manual_seed(GLOBAL_SEED)
    coord = (
        torch.rand(
            nframes, nloc, 3, dtype=torch.float64, device=env.DEVICE, generator=rng
        )
        * 3.0
    )
    atype = torch.tensor([[0, 1, 0], [1, 0, 1]], device=env.DEVICE)
    box = torch.eye(3, dtype=torch.float64, device=env.DEVICE).reshape(1, 9)
    box = box.repeat(nframes, 1) * 20.0
    # Distinct values across frames, atoms and components expose indexing errors.
    aparam = torch.linspace(
        0.1, 1.2, nframes * nloc * nda, dtype=torch.float64, device=env.DEVICE
    ).reshape(nframes, nloc, nda)
    kwargs = {"box": box, "do_atomic_virial": True}
    ref = model(coord, atype, aparam=aparam, **kwargs)
    # The old reshape mistook nloc * nda for the per-atom parameter width.
    out = model(coord, atype, aparam=aparam.reshape(nframes, nloc * nda), **kwargs)
    for key in ("atom_energy", "energy", "force", "virial", "atom_virial"):
        assert torch.isfinite(out[key]).all()
        torch.testing.assert_close(out[key], ref[key], rtol=1e-10, atol=1e-10)
    bumped = model(coord, atype, aparam=aparam + 1.5, **kwargs)
    assert not torch.allclose(out["energy"], bumped["energy"])


def test_graph_export_aparam_flat_node_axis():
    """The flat aparam axis shares the node count, independent of frame count.

    The static width of two must remain distinct from the symbolic frame
    count in both single-node and multi-frame evaluation.
    """
    from deepmd.pt_expt.model.get_model import (
        get_model,
    )

    config = {
        "type_map": ["A", "B"],
        "descriptor": {
            "type": "se_atten",
            "sel": 20,
            "rcut": _RCUT,
            "rcut_smth": 0.5,
            "neuron": [3, 6],
            "axis_neuron": 2,
            "attn_layer": 0,
            "seed": GLOBAL_SEED,
        },
        "fitting_net": {
            "neuron": [16, 16],
            "numb_aparam": 2,
            "seed": GLOBAL_SEED,
        },
    }
    model = get_model(config).to("cpu")
    model.eval()

    lower = trace_model(
        {"model": model.serialize()},
        lower_kind="graph",
    )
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
        ref = model.forward_common_lower_graph(**named, do_atomic_virial=False)
        torch.testing.assert_close(
            out["energy"], ref["energy_redu"], rtol=1e-10, atol=1e-10
        )
        aparam.add_(1.5)
        out_bump = loaded(*inputs.args)
        assert not torch.allclose(out_bump["energy"], out["energy"]), (
            f"aparam bump must change the energy (nf={nframes}, nloc={nloc})"
        )


def test_graph_export_rejects_false_canonical_claim() -> None:
    model = _model().eval()
    graph = _graph_inputs(model)
    invalid = graph._replace(
        destination_order=torch.flip(graph.destination_order, dims=(0,))
    )
    with pytest.raises(ValueError, match="destination_order"):
        trace_graph(model, graph_inputs(invalid))


@pytest.mark.parametrize("do_atomic_virial", [False, True])
def test_graph_export_public_keys(do_atomic_virial: bool) -> None:
    """The traced model translates internal derivatives to local physical outputs."""
    model = _model().eval()
    sample = graph_inputs(_graph_inputs(model))
    gm = trace_graph(model, sample, do_atomic_virial=do_atomic_virial)
    assert isinstance(gm, torch.nn.Module)
    out = gm(*sample.args)

    # public key set (graph path is local-only: force/atom_virial, NOT extended_*)
    assert "atom_energy" in out and "energy" in out and "force" in out
    assert "virial" in out
    assert "extended_force" not in out and "extended_virial" not in out
    # atom_virial appears ONLY when do_atomic_virial=True
    assert ("atom_virial" in out) == do_atomic_virial

    # values match the eager graph lower
    eager = model.forward_common_lower_graph(
        **sample.named(), destination_sorted=True, do_atomic_virial=do_atomic_virial
    )
    torch.testing.assert_close(
        out["energy"], eager["energy_redu"], rtol=1e-10, atol=1e-10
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
