# SPDX-License-Identifier: LGPL-3.0-or-later

import re
from pathlib import (
    Path,
)
from types import (
    SimpleNamespace,
)

import numpy as np
import pytest
import torch

from deepmd.pt_expt.export.compress import (
    can_auto_compress,
)
from deepmd.pt_expt.export.metadata import (
    Communication,
    archive_metadata,
    communication,
)
from deepmd.pt_expt.export.snapshot import (
    compressed_export_unsupported_reason,
    prepare_model,
    resolve_export,
)
from deepmd.pt_expt.export.tracing import (
    trace_lower,
)
from deepmd.pt_expt.kernels.dpa4c import canonical as dpa4c_canonical
from deepmd.pt_expt.kernels.dpa4c import (
    graph_compress,
)
from deepmd.pt_expt.model.get_model import (
    get_model,
)
from deepmd.pt_expt.neighbor.canonical_graph import (
    canonical_index_bytes,
)
from deepmd.pt_expt.runtime import (
    env,
)

from ..compile_utils import (
    REQUIRES_SUPPORTED_COMPILE,
)
from ..export_helpers import (
    graph_example,
    trace_model,
)

#: The compact canonical ABI and the fused spin backward are CUDA-only routes,
#: so they follow the configured backend device rather than the mere presence
#: of CUDA hardware: a run pinned to the CPU takes the generic graph lower.
_GPU = pytest.mark.skipif(
    env.DEVICE.type != "cuda",
    reason="the compact canonical and fused spin routes are CUDA only",
)


def _config() -> dict:
    return {
        "type_map": ["A", "B"],
        "descriptor": {
            "type": "dpa4c",
            "rcut": 3.0,
            "channels": 16,
            "lmax": 4,
            "n_radial": 4,
            "precision": "float64",
            "seed": 17,
        },
        "fitting_net": {
            "type": "ener",
            "neuron": [16, 16],
            "precision": "float64",
            "seed": 19,
        },
    }


def _compressed_config(channels: int = 8, lmax: int | None = None) -> dict:
    config = _config()
    descriptor = config["descriptor"]
    descriptor["channels"] = channels
    descriptor["lmax"] = (3 if channels == 128 else 2) if lmax is None else lmax
    descriptor["n_radial"] = 8
    descriptor["precision"] = "float32"
    fitting = config["fitting_net"]
    fitting["neuron"] = [32, 32]
    fitting["activation_function"] = "silu"
    fitting["precision"] = "float32"
    # The fused fitting operator has no per-layer timestep, and the shipped
    # DPA4C grades do not use one either, so the compact canonical path is
    # only reachable without it.
    fitting["resnet_dt"] = False
    return config


def test_multiblock_communication_is_specific_to_the_lower(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Canonical halo exchange belongs to its main ABI, not a sibling archive."""
    config = _compressed_config(32)
    single = get_model(config).eval()
    assert communication(single, "graph") is Communication.LOCAL
    config["descriptor"]["n_blocks"] = 2
    model = get_model(config).eval()
    assert model.atomic_model.has_message_passing_across_ranks()
    monkeypatch.setattr(dpa4c_canonical, "op_available", lambda: True)
    for kind, needs_sibling in (
        ("graph", True),
        ("dpa_canonical", False),
    ):
        assert (communication(model, kind) is Communication.SEPARATE) is needs_sibling
        if kind == "dpa_canonical":
            model.get_descriptor().enable_compression(0.5)
        data = {"model": model.serialize()}
        snapshot = resolve_export("model.pt2", data, kind, device=torch.device("cuda"))
        metadata = archive_metadata(
            snapshot.model, lower_kind=kind, canonical_route=snapshot.route
        )
        assert metadata["bounded_neighbors"] is False
        assert "graph_selection_limit" not in metadata
        assert metadata["has_message_passing"] is True
        assert metadata["has_comm_artifact"] is needs_sibling
        assert metadata["graph_main_halo"] is (kind == "dpa_canonical")
    with pytest.raises(ValueError, match="requires all neighbors"):
        resolve_export("model.pte", data, "nlist", device=torch.device("cpu"))


def _run_graph(
    model: torch.nn.Module,
    dtype: torch.dtype = torch.float64,
) -> dict[str, torch.Tensor]:
    sample = graph_example(
        model,
        nframes=2,
        nloc=7,
        dtype=dtype,
        device=env.DEVICE,
    ).args
    (
        atype,
        n_node,
        n_local,
        edge_index,
        edge_vec,
        edge_mask,
        destination_order,
        destination_row_ptr,
        source_order,
        source_row_ptr,
        fparam,
        aparam,
        charge_spin,
    ) = sample
    return model.forward_common_lower_graph(
        atype,
        n_node,
        n_local,
        edge_index,
        edge_vec,
        edge_mask,
        destination_order,
        destination_row_ptr,
        source_order,
        source_row_ptr,
        destination_sorted=True,
        do_atomic_virial=True,
        fparam=fparam,
        aparam=aparam,
        charge_spin=charge_spin,
    )


def _sample(model: torch.nn.Module) -> tuple:
    """Return a canonical graph, its flat types and a per-node moment."""
    from deepmd.dpmodel.neighbor.graph import (
        attach_edge_csr,
        build_neighbor_graph,
    )

    nodes = 24
    generator = torch.Generator(device=env.DEVICE).manual_seed(31)
    coord = 5.0 * torch.rand(
        1, nodes, 3, dtype=torch.float32, device=env.DEVICE, generator=generator
    )
    atype = torch.arange(nodes, device=env.DEVICE).reshape(1, -1) % 2
    graph = attach_edge_csr(
        build_neighbor_graph(coord, atype, None, model.get_rcut()), nodes
    )
    spin = torch.randn(
        nodes, 3, dtype=torch.float32, device=env.DEVICE, generator=generator
    )
    return graph, atype.reshape(-1), spin


def _assert_exported_outputs(
    exported: dict[str, torch.Tensor], reference: dict[str, torch.Tensor]
) -> None:
    """Compare the outputs of an exported lower with those of the autograd lower."""
    for key, name in (
        ("energy", "energy_redu"),
        ("force", "energy_derv_r"),
        ("virial", "energy_derv_c_redu"),
    ):
        torch.testing.assert_close(
            exported[key].reshape(-1),
            reference[name].reshape(-1),
            atol=8e-6,
            rtol=1e-4,
            check_dtype=False,
        )


def test_phantom_atoms_leave_energy_and_force_unchanged() -> None:
    """A mixed-nloc batch's padding must not perturb its real atoms.

    Frames of unequal atom count only share a batch when the shorter ones are
    padded to a rectangular shape, with the padded slots marked ``atype = -1``.
    Such a phantom atom stands for no physical site: the graph builders drop it
    from the edge set and the atomic model zeroes its output, so the padded
    batch has to reproduce, frame by frame, what the frames give on their own.
    """
    torch.manual_seed(1234)
    model = get_model(_config()).to(env.DEVICE)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn_like(parameter) * 0.1)
    model.eval()

    rng = np.random.default_rng(0)
    nlocs = (4, 7, 3)
    pad_nloc = max(nlocs)
    box = (np.eye(3) * 10.0).reshape(9)
    coords = [rng.uniform(0.0, 6.0, (nloc, 3)) for nloc in nlocs]
    atypes = [rng.integers(0, 2, nloc) for nloc in nlocs]

    padded_coord = np.zeros((len(nlocs), pad_nloc, 3))
    padded_atype = np.full((len(nlocs), pad_nloc), -1, dtype=np.int64)
    for index, (frame_coord, frame_atype) in enumerate(
        zip(coords, atypes, strict=True)
    ):
        padded_coord[index, : len(frame_atype)] = frame_coord
        padded_atype[index, : len(frame_atype)] = frame_atype

    def run(coord: np.ndarray, atype: np.ndarray) -> dict[str, torch.Tensor]:
        nframes = coord.shape[0]
        return model(
            torch.tensor(coord, dtype=torch.float64, device=env.DEVICE),
            torch.tensor(atype, dtype=torch.long, device=env.DEVICE),
            box=torch.tensor(
                np.tile(box, (nframes, 1)), dtype=torch.float64, device=env.DEVICE
            ),
        )

    batched = run(padded_coord, padded_atype)
    for index, (frame_coord, frame_atype) in enumerate(
        zip(coords, atypes, strict=True)
    ):
        alone = run(frame_coord[None], frame_atype[None].astype(np.int64))
        torch.testing.assert_close(
            batched["energy"].reshape(-1)[index],
            alone["energy"].reshape(-1)[0],
            atol=1.0e-12,
            rtol=1.0e-12,
        )
        torch.testing.assert_close(
            batched["force"][index, : len(frame_atype)],
            alone["force"][0],
            atol=1.0e-12,
            rtol=1.0e-12,
        )
    # Padded slots receive no gradient at all.
    phantom = torch.tensor(padded_atype, device=env.DEVICE) < 0
    assert bool(phantom.any()), "fixture must exercise padding"
    assert bool(torch.all(batched["force"][phantom] == 0.0))


def test_padding_never_reaches_the_network() -> None:
    """The node axis the graph lower receives holds the real atoms alone.

    The equivalence test above holds whether or not the phantom atoms are
    dropped, since the atomic model masks their output either way. What is
    asserted here is that they are dropped: the padded slots must cost no
    descriptor, no fitting-net evaluation and no gradient, which is the whole
    point of packing frames of unequal atom count into one batch.
    """
    model = get_model(_config()).to(env.DEVICE).eval()

    seen: list[int] = []
    lower = model.forward_common_lower_graph

    def spy(atype, *args, **kwargs):
        seen.append(int(atype.shape[0]))
        return lower(atype, *args, **kwargs)

    model.forward_common_lower_graph = spy

    rng = np.random.default_rng(5)
    nlocs = (4, 7, 3)
    pad_nloc = max(nlocs)
    padded_coord = np.zeros((len(nlocs), pad_nloc, 3))
    padded_atype = np.full((len(nlocs), pad_nloc), -1, dtype=np.int64)
    for index, nloc in enumerate(nlocs):
        padded_coord[index, :nloc] = rng.uniform(0.0, 6.0, (nloc, 3))
        padded_atype[index, :nloc] = rng.integers(0, 2, nloc)

    out = model(
        torch.tensor(padded_coord, dtype=torch.float64, device=env.DEVICE),
        torch.tensor(padded_atype, dtype=torch.long, device=env.DEVICE),
        box=torch.tensor(
            np.tile((np.eye(3) * 10.0).reshape(9), (len(nlocs), 1)),
            dtype=torch.float64,
            device=env.DEVICE,
        ),
    )

    assert seen == [sum(nlocs)], (
        f"the lower saw {seen} nodes; the batch holds {sum(nlocs)} real atoms "
        f"padded to {len(nlocs) * pad_nloc} slots"
    )
    # The public output still carries the padded shape the callers expect.
    assert out["force"].shape == (len(nlocs), pad_nloc, 3)


@pytest.mark.parametrize("vacuum_ref", [False, True])  # isolated-atom reference
def test_compiled_lower_accepts_a_compacted_node_axis(vacuum_ref: bool) -> None:
    """The compiled artifact must not carry ``N == nframes * nloc`` as a guard.

    Its trace is taken on a uniform system, where the flat node axis happens to
    be the product of the frame count and the atom count. Dropping the padding
    breaks that relation, so this exercises the compiled lower on a batch where
    it no longer holds, and holds the result against the eager graph path,
    which takes the same compaction. Both public layouts preserve force-loss
    gradients, including the isolated-atom reference when it is enabled.
    """
    from deepmd.pt_expt.execution.model import (
        ModelExecutor,
    )

    torch.manual_seed(0)
    config = _config()
    config["type_map"] = ["O", "H"]
    config["preset_out_bias"] = {"energy": {"O": -3.0, "H": 0.5}}
    config["descriptor"]["channels"] = 8
    config["descriptor"]["add_chg_spin_ebd"] = True
    config["descriptor"]["default_chg_spin"] = [0.0, 1.0]
    config["fitting_net"]["neuron"] = [8, 8]
    config["fitting_net"]["vacuum_ref"] = vacuum_ref
    model = get_model(config).to(env.DEVICE).train()
    assert model.get_fitting_net().needs_vacuum_descriptor() == vacuum_ref
    compiled = ModelExecutor(model)

    rng = np.random.default_rng(0)
    nlocs = (4, 7, 3)
    pad_nloc = max(nlocs)
    padded_coord = np.zeros((len(nlocs), pad_nloc, 3))
    padded_atype = np.full((len(nlocs), pad_nloc), -1, dtype=np.int64)
    for index, nloc in enumerate(nlocs):
        padded_coord[index, :nloc] = rng.uniform(0.0, 6.0, (nloc, 3))
        padded_atype[index, :nloc] = rng.integers(0, 2, nloc)

    args = (
        torch.tensor(padded_coord, dtype=torch.float64, device=env.DEVICE),
        torch.tensor(padded_atype, dtype=torch.long, device=env.DEVICE),
        torch.tensor(
            np.tile((np.eye(3) * 10.0).reshape(1, 3, 3), (len(nlocs), 1, 1)),
            dtype=torch.float64,
            device=env.DEVICE,
        ),
    )
    got = compiled(*args)
    expected = model(*args)

    assert got["force"].shape == (len(nlocs), pad_nloc, 3)
    phantom = args[1] < 0
    assert bool(torch.all(got["force"][phantom] == 0.0))
    ragged = compiled(
        args[0][~phantom],
        args[1][~phantom],
        n_node=torch.tensor(nlocs, dtype=torch.int64, device=env.DEVICE),
        box=args[2],
    )
    parameters = tuple(p for p in model.parameters() if p.requires_grad)
    expected_gradients = torch.autograd.grad(
        expected["energy"].sum() + expected["force"].square().sum(),
        parameters,
        allow_unused=True,
    )
    for result, force in (
        (got, expected["force"]),
        (ragged, expected["force"][~phantom]),
    ):
        torch.testing.assert_close(result["energy"], expected["energy"])
        torch.testing.assert_close(result["virial"], expected["virial"])
        torch.testing.assert_close(result["force"], force)
        gradients = torch.autograd.grad(
            result["energy"].sum() + result["force"].square().sum(),
            parameters,
            allow_unused=True,
        )
        for actual, reference in zip(gradients, expected_gradients, strict=True):
            if reference is None:
                assert actual is None
            else:
                torch.testing.assert_close(actual, reference)


def test_multiblock_compiled_lower_keeps_node_and_edge_axes_dynamic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-block DPA4C force-loss compilation must not specialize ``N`` or ``E``.

    ``BlockAttention`` applies ``soft_saturate`` on both the node and edge
    axes; any operation whose second-order backward queries concrete tensor
    sizes turns those symbolic axes into per-batch constants and triggers a
    full recompilation whenever ``N`` or ``E`` changes.
    """
    from torch._dynamo.testing import (
        CompileCounterWithBackend,
    )

    from deepmd.pt_expt.execution.model import (
        ModelExecutor,
    )

    torch.manual_seed(7)
    config = {
        "type_map": ["Fe", "C"],
        "spin": {
            "scheme": "native",
            "use_spin": ["Fe"],
        },
        "bridging_method": "zbl",
        "preset_out_bias": {
            "energy": {
                "Fe": {"value": -3405.0, "spin": 3.7},
                "C": {"value": -156.0, "spin": 1.7},
            }
        },
        "descriptor": {
            "type": "dpa4c",
            "rcut": 4.5,
            "channels": 8,
            "lmax": 2,
            "n_radial": 4,
            "n_blocks": 2,
            "precision": "float64",
            "seed": 17,
        },
        "fitting_net": {
            "type": "ener",
            "neuron": [8, 8],
            "activation_function": "silu",
            "vacuum_ref": True,
            "precision": "float64",
            "seed": 19,
        },
    }
    model = get_model(config).to(env.DEVICE).train()
    compiled = ModelExecutor(model)

    backend = CompileCounterWithBackend("aot_eager")
    orig_compile = torch.compile
    monkeypatch.setattr(
        torch,
        "compile",
        lambda fn, **kw: orig_compile(
            fn, backend=backend, dynamic=kw.get("dynamic", True)
        ),
    )

    torch._dynamo.reset()
    parameters = tuple(p for p in model.parameters() if p.requires_grad)
    rng = np.random.default_rng(13)
    # Frame counts avoid small structural widths (1, 2, 3, 4, 8) so the first
    # call hits no duck-shape coincidence with static feature dimensions.
    compile_counts = []
    for nframes, nloc, cell in ((5, 4, 3.2), (7, 5, 3.4), (11, 6, 3.6)):
        coord = torch.tensor(
            rng.uniform(0.0, cell, (nframes, nloc, 3)),
            dtype=torch.float64,
            device=env.DEVICE,
        )
        atype = torch.tensor(
            rng.integers(0, 2, (nframes, nloc)),
            dtype=torch.long,
            device=env.DEVICE,
        )
        box = torch.tensor(
            np.tile((np.eye(3) * cell).reshape(1, 9), (nframes, 1)),
            dtype=torch.float64,
            device=env.DEVICE,
        )
        spin = torch.tensor(
            rng.normal(0.0, 1.0, (nframes, nloc, 3)),
            dtype=torch.float64,
            device=env.DEVICE,
        )

        expected = model(coord, atype, box=box, spin=spin)
        got = compiled(coord, atype, box=box, spin=spin)
        for key in ("energy", "force", "force_mag", "virial"):
            torch.testing.assert_close(got[key], expected[key])

        expected_loss = (
            expected["energy"].square().sum()
            + expected["force"].square().sum()
            + expected["force_mag"].square().sum()
        )
        got_loss = (
            got["energy"].square().sum()
            + got["force"].square().sum()
            + got["force_mag"].square().sum()
        )
        expected_grads = torch.autograd.grad(
            expected_loss, parameters, allow_unused=True
        )
        got_grads = torch.autograd.grad(got_loss, parameters, allow_unused=True)
        for actual, reference in zip(got_grads, expected_grads, strict=True):
            if reference is None:
                assert actual is None
            else:
                torch.testing.assert_close(actual, reference)

        compile_counts.append(backend.frame_count)

    assert compile_counts[0] > 0
    assert len(set(compile_counts)) == 1
    torch._dynamo.reset()


@pytest.mark.parametrize("task_state", ["vacuum_reference", "contact_edges"])
@REQUIRES_SUPPORTED_COMPILE
def test_shared_weights_preserve_task_local_compiled_outputs(task_state: str) -> None:
    """Sharing weights preserves each task's own energy, force and virial."""
    from deepmd.pt_expt.execution.model import (
        compile_tasks,
    )
    from deepmd.pt_expt.execution.training import (
        CompileScope,
    )

    models = []
    for task in range(2):
        has_preset = task_state == "vacuum_reference" and task == 0
        config = _config()
        config["type_map"] = ["O", "H"]
        config["descriptor"].update({"channels": 8, "lmax": 2})
        if task_state == "contact_edges":
            config["descriptor"]["contact_clamp"] = 0.75
        config["fitting_net"].update(
            {"neuron": [8, 8], "dim_case_embd": 2, "vacuum_ref": True}
        )
        if has_preset:
            config["preset_out_bias"] = {"energy": {"O": -3.0, "H": 0.5}}
        model = get_model(config).to(env.DEVICE).train()
        assert model.get_fitting_net().vacuum_ref == has_preset
        if models:
            model.get_descriptor().share_params(
                models[0].get_descriptor(), 0, resume=True
            )
            model.get_fitting_net().share_params(
                models[0].get_fitting_net(), 0, resume=True
            )
        models.append(model)

    if task_state == "contact_edges":
        # Only the second task has observed three shorter O-H contacts.
        clamp = models[1].get_descriptor().contact_clamp
        types = torch.zeros(3, dtype=torch.long, device=env.DEVICE)
        clamp.observe(
            torch.tensor([0.21, 0.22, 0.23], dtype=torch.float64, device=env.DEVICE),
            types,
            types + 1,
            types == 0,
            torch.arange(3, device=env.DEVICE),
        )
    coord = torch.tensor(
        [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=torch.float64,
        device=env.DEVICE,
    )
    atype = torch.tensor([0, 1, 1], device=env.DEVICE)
    n_node = torch.tensor([3], device=env.DEVICE)
    tasks = {str(i): model for i, model in enumerate(models)}
    executors = compile_tasks(
        tasks,
        {key: {CompileScope.MODEL} for key in tasks},
        compile_opts={},
        compile_eval=False,
        shared_links=None,
    )
    reference_energies = []
    for key, model in tasks.items():
        expected = model.forward_ragged(coord, atype, n_node)
        reference_energies.append(expected["energy"].detach())
        actual = executors[key](coord, atype, n_node=n_node)
        for name in ("energy", "force", "virial"):
            torch.testing.assert_close(actual[name], expected[name])
    assert not torch.allclose(*reference_energies)


def test_vacuum_descriptor_matches_reference_graph() -> None:
    """The isolated atoms are evaluated on the graph route, without padding.

    DPA4C reports an unbounded neighbor capacity, so a dense neighbor list of
    that width would hold one padded edge per slot and per type; the graph
    route holds no real edge. The result must equal the reference rows the
    training route appends to a real graph.
    """
    from deepmd.dpmodel.neighbor.graph import (
        build_neighbor_graph,
    )

    config = _config()
    config["type_map"] = ["O", "H"]
    config["preset_out_bias"] = {"energy": {"O": -3.0, "H": 0.5}}
    config["descriptor"].update({"channels": 8, "lmax": 2})
    config["fitting_net"].update({"neuron": [8, 8], "vacuum_ref": True})
    model = get_model(config).to(env.DEVICE).eval()
    am = model.atomic_model
    assert am.fitting_net.needs_vacuum_descriptor()

    vacuum = am.vacuum_descriptor()
    assert vacuum.shape == (2, am.descriptor.get_dim_out())

    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.1, 0.2, -0.1], [-0.4, 0.9, 0.3]]],
        dtype=torch.float64,
        device=env.DEVICE,
    )
    atype = torch.tensor([[0, 1, 1]], dtype=torch.long, device=env.DEVICE)
    graph = build_neighbor_graph(
        coord, atype, None, config["descriptor"]["rcut"], with_csr=True
    )
    graph, atype_all, _, _ = am.append_vacuum_frames(
        graph, atype.reshape(-1), None, None
    )
    gg = am.descriptor.call_graph(
        graph, atype_all, type_embedding=am.descriptor.graph_type_embedding_table()
    ).invariant
    torch.testing.assert_close(vacuum, gg[3:], rtol=0.0, atol=0.0)


def test_ragged_and_padded_batches_agree() -> None:
    """The two layouts are two spellings of one batch, so they must agree.

    This is the invariant the whole flat-node-axis path rests on: concatenating
    the frames rather than padding them to a common width changes how the batch
    is stored, and nothing about the physics it describes.
    """
    torch.manual_seed(11)
    model = get_model(_config()).to(env.DEVICE)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn_like(parameter) * 0.1)
    model.eval()

    rng = np.random.default_rng(0)
    nlocs = (4, 7, 3)
    pad_nloc, boxlen = max(nlocs), 10.0
    padded_coord = np.zeros((len(nlocs), pad_nloc, 3))
    padded_atype = np.full((len(nlocs), pad_nloc), -1, dtype=np.int64)
    flat_coord, flat_atype = [], []
    for index, nloc in enumerate(nlocs):
        coord = rng.uniform(0.0, 6.0, (nloc, 3))
        atype = rng.integers(0, 2, nloc)
        padded_coord[index, :nloc] = coord
        padded_atype[index, :nloc] = atype
        flat_coord.append(coord)
        flat_atype.append(atype)

    padded = model(
        torch.tensor(padded_coord, dtype=torch.float64, device=env.DEVICE),
        torch.tensor(padded_atype, dtype=torch.long, device=env.DEVICE),
        box=torch.tensor(
            np.tile((np.eye(3) * boxlen).reshape(9), (len(nlocs), 1)),
            dtype=torch.float64,
            device=env.DEVICE,
        ),
    )
    ragged = model.forward_ragged(
        torch.tensor(
            np.concatenate(flat_coord), dtype=torch.float64, device=env.DEVICE
        ),
        torch.tensor(np.concatenate(flat_atype), dtype=torch.long, device=env.DEVICE),
        torch.tensor(nlocs, dtype=torch.long, device=env.DEVICE),
        torch.tensor(
            np.tile(np.eye(3)[None] * boxlen, (len(nlocs), 1, 1)),
            dtype=torch.float64,
            device=env.DEVICE,
        ),
    )

    torch.testing.assert_close(ragged["energy"], padded["energy"])
    offset = 0
    for index, nloc in enumerate(nlocs):
        torch.testing.assert_close(
            ragged["force"][offset : offset + nloc],
            padded["force"][index, :nloc],
        )
        offset += nloc
    assert offset == ragged["force"].shape[0], "the ragged axis holds real atoms only"


def test_graph_force_loss_trains_descriptor() -> None:
    model = get_model(_config()).to(env.DEVICE).train()
    assert model.get_descriptor().uses_graph_lower()
    result = _run_graph(model)
    for key in ("energy", "energy_redu", "energy_derv_r", "energy_derv_c_redu"):
        assert torch.isfinite(result[key]).all(), key
    loss = result["energy_redu"].square().mean()
    loss = loss + result["energy_derv_r"].square().mean()
    loss.backward()
    descriptor = model.get_descriptor()
    gradients = {
        name: parameter.grad for name, parameter in descriptor.named_parameters()
    }
    for name, gradient in gradients.items():
        assert gradient is not None, name
        assert torch.isfinite(gradient).all(), name


def test_graph_export() -> None:
    model = get_model(_config()).to("cpu").eval()
    lower = trace_model(
        {"model": model.serialize()},
        lower_kind="graph",
        do_atomic_virial=True,
    )
    assert isinstance(lower.program, torch.export.ExportedProgram)


@pytest.mark.parametrize("fold_charge", [False, True])
def test_compressed_graph_export(
    monkeypatch: pytest.MonkeyPatch, fold_charge: bool
) -> None:
    monkeypatch.setenv("DP_CUDA_INFER", "1")
    config = _compressed_config()
    if fold_charge:
        config["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[2.0, 3.0])
        monkeypatch.setattr(graph_compress, "cuda_shape_available", lambda _: False)
    model = get_model(config).to("cpu").eval()
    model.get_descriptor().enable_compression(min_nbor_dist=0.5)
    lower = trace_model(
        {"model": model.serialize()},
        lower_kind="graph",
        do_atomic_virial=True,
        aoti=True,
    )
    assert isinstance(lower.program, torch.export.ExportedProgram)
    assert lower.metadata["graph_edge_dtype"] == "float32"
    assert ("charge_state_constants" in lower.metadata) is fold_charge
    if fold_charge:
        assert any(lower.metadata["charge_state_constants"])


def test_charge_state_with_comm_is_rejected_before_compilation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Independent compiled lowers cannot share one mutable charge state."""
    from deepmd.pt_expt.export import (
        serialization,
    )

    config = _compressed_config()
    config["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[0.0, 1.0])
    model = get_model(config).eval()
    model.get_descriptor().enable_compression(0.5)
    from deepmd.pt_expt.export import (
        metadata,
    )

    monkeypatch.setattr(
        metadata, "communication", lambda model, kind: Communication.SEPARATE
    )
    monkeypatch.setattr(
        torch._inductor,
        "aoti_compile_and_package",
        lambda *args, **kwargs: pytest.fail("compilation must not start"),
    )

    with pytest.raises(ValueError, match="independent constants"):
        serialization.deserialize_to_file(
            "unused.pt2",
            {"model": model.serialize()},
            lower_kind="graph",
        )


@_GPU
@pytest.mark.parametrize("channels", [8, 64])  # compressed channel width
def test_compact_canonical_export_accepts_source_csr_placeholders(
    monkeypatch: pytest.MonkeyPatch,
    channels: int,
) -> None:
    """The exported compact lower takes placeholders for the source CSR.

    The source CSR keeps extents of its own in the export, so a caller that
    declines the per-atom virial passes two-entry placeholders in its place.
    The program then returns a zero per-atom virial and every other output of
    the complete graph unchanged.
    """
    monkeypatch.setenv("DP_CUDA_INFER", "2")
    model = get_model(_compressed_config(channels)).to("cpu").eval()
    model.get_descriptor().enable_compression(min_nbor_dist=0.5)
    lower = trace_model(
        {"model": model.serialize()},
        lower_kind="dpa_canonical",
        do_atomic_virial=True,
    )
    assert isinstance(lower.program, torch.export.ExportedProgram)
    assert lower.metadata["lower_input_kind"] == "dpa_canonical"
    assert lower.metadata["canonical_evaluator"] == "dpa4c"
    assert lower.metadata["graph_edge_dtype"] == "float32"
    assert lower.metadata["canonical_index_dtype"] == "auto"
    assert lower.metadata["canonical_index_storage"] == "byte_words"
    # Storage past the real edges holds guard rows, so a generous edge axis
    # keeps every edge of the synthetic system. The inputs reside on the
    # device the program was exported for.
    device = next(
        node.meta["val"].device
        for node in lower.program.graph_module.graph.nodes
        if node.op == "placeholder"
    )
    inputs = graph_example(
        model,
        capacity=4096,
        nframes=2,
        nloc=7,
        dtype=torch.float32,
        device=device,
        canonical=True,
    ).args
    program = lower.program.module()
    complete = program(*inputs)
    declined = program(*inputs[:6], inputs[6].new_zeros(2), inputs[7].new_zeros(2))
    assert complete["atom_virial"].any()
    assert not declined["atom_virial"].any()
    assert declined.keys() == complete.keys()
    for key, value in complete.items():
        if key != "atom_virial":
            assert torch.equal(declined[key], value), key


@_GPU
def test_a_multi_block_export_reads_its_border_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The compact lower of further message-passing blocks reads its border plan.

    The communicator and the border plan follow the graph by name, since their
    positions are those of the long-range inputs of the energy lower; a program
    that took them for long-range inputs would ignore the halo rows of a
    decomposed frame and give wrong energies on several ranks. Each of them
    must reach the fused operator, and the metadata must announce the message
    passing, the border plan of the main program, and
    the reverse edges that the fused operator of several blocks reads.
    """
    monkeypatch.setenv("DP_CUDA_INFER", "2")
    config = _compressed_config(32)
    config["descriptor"]["n_blocks"] = 2
    model = get_model(config).to("cpu").eval()
    model.get_descriptor().enable_compression(min_nbor_dist=0.5)
    lower = trace_model(
        {"model": model.serialize()},
        lower_kind="dpa_canonical",
        do_atomic_virial=True,
    )
    assert lower.metadata["graph_main_halo"]
    assert lower.metadata["has_message_passing"]
    assert lower.metadata["canonical_requires_reciprocal"]
    user_inputs = lower.program.graph_signature.user_inputs
    placeholders = {
        node.name: node
        for node in lower.program.graph_module.graph.nodes
        if node.op == "placeholder"
    }
    for name, expected in zip(
        user_inputs[-3:], ("communicator", "halo_send", "halo_swaps"), strict=True
    ):
        assert name.startswith(expected), user_inputs
        assert any(
            user.target
            is torch.ops.deepmd.dpa4c_canonical_compress_energy_force.default
            for user in placeholders[name].users
        ), name


@pytest.mark.parametrize(
    ("change", "condition"),
    [
        ({"pair_exclude_types": [[0, 1]]}, "pair_exclude_types"),
        ({"fitting_net": {"resnet_dt": True}}, "energy fitting"),
    ],
)
def test_a_multi_block_model_the_canonical_operators_cannot_serve_is_refused(
    change: dict, condition: str
) -> None:
    """A compressed model of several blocks is refused rather than evaluated uncompressed.

    The operators of a generic lower evaluate one block, so a compressed model
    of several blocks that the compact canonical operators of a CUDA target do
    not serve, here one that excludes a type pair or whose energy fitting
    takes a timestep per layer, would evaluate its descriptor through the
    uncompressed equations there. The automatic selection of the lower
    reports the failing condition instead, and a freeze learns it from the
    uncompressed model. The judgment reads the configuration alone, so the
    test targets CUDA on any device.
    """
    config = _compressed_config(32)
    config["descriptor"]["n_blocks"] = 2
    for key, value in change.items():
        if isinstance(value, dict):
            config[key].update(value)
        else:
            config[key] = value
    model = get_model(config).to("cpu").eval()
    pattern = f"compact canonical.*{condition}"
    assert re.search(
        pattern,
        compressed_export_unsupported_reason(model, device=torch.device("cuda")) or "",
    )
    model.get_descriptor().enable_compression(min_nbor_dist=0.5)
    with pytest.raises(ValueError, match=pattern):
        resolve_export(
            "model.pt2",
            {"model": model.serialize()},
            "auto",
            device=torch.device("cuda"),
        )


def test_linear_model_rejects_incompatible_neighborhoods() -> None:
    """A DPA3 quota cannot truncate a DPA4C term's full neighborhood."""
    from .test_export_with_comm import (
        _DPA3_CONFIG,
    )

    first = _compressed_config(32)
    first["descriptor"] = _DPA3_CONFIG["descriptor"].copy()
    with pytest.raises(ValueError, match=r"full neighbor list.*bounded"):
        get_model(
            {
                "type": "linear_ener",
                "type_map": first["type_map"],
                "models": [first, _compressed_config(32)],
                "weights": "mean",
            }
        )


def test_compression_checks_each_term_of_a_linear_model() -> None:
    """A multi-block term needs a canonical evaluator for the entire composition."""
    first = _compressed_config(32)
    second = _compressed_config(32)
    second["descriptor"]["n_blocks"] = 2
    config = {
        "type": "linear_ener",
        "type_map": first["type_map"],
        "models": [first, second],
        "weights": "mean",
    }
    model = get_model(config).to("cpu").eval()
    cuda = torch.device("cuda")
    reason = compressed_export_unsupported_reason(model, device=cuda)
    assert reason is not None and "composition cannot be fused" in reason
    model.atomic_model.enable_compression(0.5, 1.0, 0.002, 0.002)
    data = {"model": model.serialize()}
    for kind in ("auto", "graph", "dpa_canonical"):
        with pytest.raises(ValueError, match=re.escape(reason)):
            resolve_export("model.pt2", data, kind, device=cuda)
    with pytest.raises(ValueError, match="requires all neighbors"):
        resolve_export("model.pt2", data, "nlist", device=cuda)
    cpu = resolve_export("model.pt2", data, "auto", device=torch.device("cpu"))
    assert cpu.lower_kind == "graph"


def test_compression_preflight_checks_canonical_operator_availability(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _compressed_config(32)
    config["descriptor"]["n_blocks"] = 2
    model = get_model(config).to("cpu").eval()
    # The generic single-block operator is not part of this deployment.
    monkeypatch.setattr(graph_compress, "op_available", lambda spin=False: False)
    from deepmd.pt_expt.kernels.utils import (
        kernel_target,
    )

    target = torch.device("cuda")
    with kernel_target(target):
        monkeypatch.setattr(dpa4c_canonical, "op_available", lambda: True)
        assert can_auto_compress(model)
        monkeypatch.setattr(dpa4c_canonical, "op_available", lambda: False)
        assert not can_auto_compress(model)
        assert (
            "lacks the compact canonical operators"
            in compressed_export_unsupported_reason(model)
        )
    plain = {"model": model.serialize()}
    model.get_descriptor().enable_compression(0.5)
    assert dpa4c_canonical.canonical_model_eligible(model, device=target)

    monkeypatch.setattr(dpa4c_canonical, "op_available", lambda: True)
    data = {"model": model.serialize()}
    path = str(tmp_path / "model.pt2")
    assert (
        resolve_export(path, data, "auto", device=target).lower_kind == "dpa_canonical"
    )
    assert resolve_export(path, plain, "graph", device=target).lower_kind == "graph"
    with pytest.raises(ValueError, match="requires the compact canonical"):
        resolve_export(path, data, "graph", device=target)
    with pytest.raises(ValueError, match="requires the compact canonical"):
        trace_model(data, lower_kind="graph", device=target)
    with pytest.raises(ValueError, match="requires all neighbors"):
        trace_model(data, lower_kind="nlist", device=target)


def test_cpu_rejects_compressed_models_with_canonical_charge_tables() -> None:
    """A CPU export cannot update folded charge tables through the portable equations."""
    cpu = torch.device("cpu")
    config = _compressed_config(32)
    config["descriptor"].update(
        n_blocks=2, add_chg_spin_ebd=True, default_chg_spin=[0.0, 1.0]
    )
    model = get_model(config).to(cpu).eval()
    plain = {"model": model.serialize()}
    assert resolve_export("model.pt2", plain, "auto", device=cpu).lower_kind == "graph"
    reason = compressed_export_unsupported_reason(model, device=cpu)
    assert reason is not None and "run on CUDA devices" in reason
    model.get_descriptor().enable_compression(0.5)
    data = {"model": model.serialize()}
    with pytest.raises(ValueError, match=re.escape(reason)):
        resolve_export("model.pt2", data, "auto", device=cpu)


def test_a_freeze_judges_a_case_embedding_as_the_export_folds_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A model of several blocks with a case embedding deploys compressed.

    The export folds the case embedding of a deployed branch into the first
    layer of its fitting, which the fused fitting kernels then reproduce, so
    the judgment of a freeze before compression folds it too, on a copy that
    leaves the model unchanged.
    """
    monkeypatch.setattr(dpa4c_canonical, "op_available", lambda: True)
    config = _compressed_config(32)
    config["descriptor"]["n_blocks"] = 2
    config["fitting_net"]["dim_case_embd"] = 2
    model = get_model(config).to("cpu").eval()
    model.set_case_embd(1)
    assert (
        compressed_export_unsupported_reason(model, device=torch.device("cuda")) is None
    )
    assert model.get_fitting_net().dim_case_embd == 2


@_GPU
@pytest.mark.parametrize("index_dtype", [torch.uint32, torch.int64])
def test_canonical_atom_virial_sums_to_frame(
    monkeypatch: pytest.MonkeyPatch,
    index_dtype: torch.dtype,
) -> None:
    """The complete source CSR attributes the frame virial to its atoms."""
    monkeypatch.setenv("DP_CUDA_INFER", "2")
    model = get_model(_compressed_config(64)).to(env.DEVICE).eval()
    graph, atype, _spin = _sample(model)
    model.get_descriptor().enable_compression(min_nbor_dist=0.5)
    physical = int(graph.destination_row_ptr[-1])
    result = model.forward_lower_canonical_graph(
        atype,
        graph.n_node,
        graph.n_node.clone(),
        graph.edge_index[0, :physical].to(index_dtype).contiguous(),
        graph.edge_vec[:physical].contiguous(),
        graph.destination_row_ptr,
        graph.source_row_ptr,
        graph.source_order[:physical].to(torch.int64).contiguous(),
        do_atomic_virial=True,
    )
    assert torch.isfinite(result["atom_virial"]).all()
    assert result["atom_virial"].any()
    torch.testing.assert_close(
        result["atom_virial"].reshape(-1, 3, 3).sum(0),
        result["virial"].reshape(3, 3),
        atol=8e-6,
        rtol=1e-4,
        check_dtype=False,
    )


@_GPU
@pytest.mark.parametrize("channels", [8, 64, 128])  # compressed channel width
def test_auto_lower_kind_selects_compact_canonical(channels: int) -> None:
    model = get_model(_compressed_config(channels)).to("cpu").eval()
    model.get_descriptor().enable_compression(min_nbor_dist=0.5)
    data = {"model": model.serialize()}
    assert resolve_export("model.pt2", data, "auto").lower_kind == "dpa_canonical"


def test_a_case_embedding_reaches_the_fused_fitting_operator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A branch of a shared fitting network keeps the fused fitting operator.

    The branch carries a fixed one-hot case embedding, which the fused fitting
    operator does not read. Export folds it into the first layer of the
    fitting network, so the exported graph lower evaluates the network with
    that operator and reproduces the autograd lower of the model as trained.
    """
    monkeypatch.setenv("DP_CUDA_INFER", "1")
    # The fitting network of the compressed configuration is the one that the
    # fused operator evaluates; the descriptor stays uncompressed.
    config = _compressed_config()
    config["fitting_net"]["dim_case_embd"] = 3
    model = get_model(config).to(env.DEVICE).eval()
    model.get_fitting_net().set_case_embd(1)
    lower = trace_model(
        {"model": model.serialize()},
        lower_kind="graph",
        do_atomic_virial=True,
    )
    targets = {str(node.target) for node in lower.program.graph_module.graph.nodes}
    assert "deepmd.graph_fitting.default" in targets
    dtype = getattr(torch, lower.metadata["graph_edge_dtype"])
    sample = graph_example(
        model, nframes=2, nloc=7, dtype=dtype, device=env.DEVICE
    ).args
    _assert_exported_outputs(lower.program.module()(*sample), _run_graph(model, dtype))


@_GPU
def test_a_case_embedding_deploys_on_the_compact_canonical_lower(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A branch of a shared fitting network exports like a single-task model.

    The branch carries a fixed one-hot case embedding, which export folds into
    the first layer of the fitting network, next to the vacuum reference. The
    compressed model then selects the compact canonical schema, and the
    exported program reproduces the autograd lower of the model as trained.
    """
    monkeypatch.setenv("DP_CUDA_INFER", "2")
    config = _compressed_config()
    config["type_map"] = ["O", "H"]
    config["fitting_net"].update({"dim_case_embd": 3, "vacuum_ref": True})
    config["preset_out_bias"] = {"energy": {"O": -3.0, "H": 0.5}}
    model = get_model(config).to(env.DEVICE).eval()
    model.get_fitting_net().set_case_embd(1)
    model.get_descriptor().enable_compression(min_nbor_dist=0.5)
    data = {"model": model.serialize()}
    snapshot = resolve_export("model.pt2", data, "auto")
    assert snapshot.lower_kind == "dpa_canonical"
    with snapshot.kernel_policy():
        lower = trace_lower(
            prepare_model(snapshot, do_atomic_virial=True, with_comm=False)
        )
    assert lower.metadata["canonical_evaluator"] == "dpa4c"
    assert model.get_fitting_net().dim_case_embd == 3

    graph, atype, _moment = _sample(model)
    reference = model.forward_common_lower_graph(
        atype,
        graph.n_node,
        graph.n_node.clone(),
        graph.edge_index,
        graph.edge_vec,
        graph.edge_mask,
        destination_order=graph.destination_order,
        destination_row_ptr=graph.destination_row_ptr,
        source_order=graph.source_order,
        source_row_ptr=graph.source_row_ptr,
        destination_sorted=bool(graph.destination_sorted),
    )
    physical = int(graph.destination_row_ptr[-1])
    inputs = (
        atype,
        graph.n_node,
        graph.n_node.clone(),
        canonical_index_bytes(
            graph.edge_index[0][:physical].to(torch.uint32).contiguous()
        ),
        graph.edge_vec[:physical].contiguous(),
        graph.destination_row_ptr,
        graph.source_row_ptr,
        graph.source_order[:physical].to(torch.int64).contiguous(),
    )
    deployed = lower.program.module()(*inputs)
    _assert_exported_outputs(deployed, reference)


def test_the_graph_lower_conditions_each_frame_on_its_own_charge_state() -> None:
    """The frame condition must survive the model seam and stay per frame.

    The atomic model forwards ``charge_spin`` only to descriptors that
    declare the capability, and the graph lower flattens every frame onto one
    node axis, so a batch of mixed charge states exercises both the seam and
    the node-to-frame map.
    """
    config = _config()
    config["descriptor"]["add_chg_spin_ebd"] = True
    config["descriptor"]["default_chg_spin"] = [0.0, 1.0]
    model = get_model(config).to(env.DEVICE).eval()
    descriptor = model.get_descriptor()
    assert descriptor.supports_charge_spin()

    # The condition output projection is zero initialized, so an untrained
    # model would be inert and the comparison below would hold vacuously.
    head = descriptor.charge_spin_embedding.network.layers[-1]
    generator = torch.Generator(device=head.w.device).manual_seed(5)
    with torch.no_grad():
        head.w.copy_(
            torch.randn(
                head.w.shape,
                dtype=head.w.dtype,
                device=head.w.device,
                generator=generator,
            )
            * 0.5
        )

    sample = graph_example(
        model,
        nframes=2,
        nloc=7,
        dtype=torch.float64,
        device=env.DEVICE,
    ).args

    def energy(second_state: list[float]) -> torch.Tensor:
        return model.forward_common_lower_graph(
            *sample[:10],
            destination_sorted=True,
            do_atomic_virial=True,
            fparam=sample[10],
            aparam=sample[11],
            charge_spin=torch.tensor(
                [[0.0, 1.0], second_state],
                dtype=torch.float64,
                device=env.DEVICE,
            ),
        )["energy_redu"]

    neutral, mixed = energy([0.0, 1.0]), energy([2.0, 3.0])
    torch.testing.assert_close(neutral[0], mixed[0], atol=0.0, rtol=0.0)
    assert float((mixed[1] - neutral[1]).detach().abs().max()) > 0.0


def test_an_uncompressed_export_keeps_the_charge_state_as_a_runtime_input() -> None:
    """An uncompressed artifact conditions at run time, not at export time.

    Whether a deployed model accepts a charge state is a property of
    compression rather than of the export format: the graph lower carries a
    conditioning slot with a dynamic frame axis, and only the fold of the
    compact canonical path removes it.
    """
    config = _compressed_config()
    config["descriptor"]["add_chg_spin_ebd"] = True
    config["descriptor"]["default_chg_spin"] = [2.0, 3.0]
    model = get_model(config).to("cpu").eval()
    lower = trace_model(
        {"model": model.serialize()},
        lower_kind="graph",
        do_atomic_virial=True,
    )
    assert lower.metadata["dim_chg_spin"] == 2
    assert lower.metadata["default_chg_spin"] == [2.0, 3.0]
    assert lower.input_names[-1] == "charge_spin"
    charge_input = lower.program.graph_signature.user_inputs[-1]
    assert any(
        node.name == charge_input and node.users
        for node in lower.program.graph.find_nodes(op="placeholder")
    )


@_GPU
def test_a_baked_charge_state_reaches_the_compact_canonical_lower() -> None:
    """Compression must remove the runtime condition, not just satisfy it.

    The compact canonical argument list carries no conditioning slot, and
    evaluation rejects an artifact that claims to need one. A charge-
    conditioned model reaches that lower only because compression folds the
    charge state into the frozen tables and the snapshot then reports a zero
    runtime condition width.
    """
    config = _compressed_config()
    config["descriptor"]["add_chg_spin_ebd"] = True
    config["descriptor"]["default_chg_spin"] = [2.0, 3.0]
    model = get_model(config).to("cpu").eval()
    assert model.get_dim_chg_spin() == 2
    snapshot = resolve_export("model.pt2", {"model": model.serialize()}, "auto")
    assert snapshot.lower_kind == "graph"

    descriptor = model.get_descriptor()
    descriptor.enable_compression(min_nbor_dist=0.5)
    assert model.get_dim_chg_spin() == 0
    compressed = resolve_export("model.pt2", {"model": model.serialize()}, "auto")
    assert compressed.lower_kind == "dpa_canonical"


def test_compact_canonical_eligibility_rejects_other_descriptors() -> None:
    from deepmd.pt_expt.kernels.dpa4c.canonical import (
        canonical_model_eligible,
    )

    learned = SimpleNamespace(
        descriptor=SimpleNamespace(compress=True),
        fitting_net=object(),
    )
    model = SimpleNamespace(
        atomic_model=SimpleNamespace(fused_decomposition=lambda: (learned, None))
    )
    assert not canonical_model_eligible(model)


@pytest.mark.skipif(
    not graph_compress.ef_op_available(),
    reason="the fused DPA4C energy-force operators are required",
)
@pytest.mark.parametrize("channels", [8, 64])
def test_compressed_level_two_matches_autograd(
    monkeypatch: pytest.MonkeyPatch,
    channels: int,
) -> None:
    """Compare the fused composition against differentiation on the same graph."""
    from deepmd.pt_expt.model import (
        make_model,
    )

    model = get_model(_compressed_config(channels)).to(env.DEVICE).eval()
    model.get_descriptor().enable_compression(min_nbor_dist=0.5)
    monkeypatch.setenv("DP_CUDA_INFER", "2")
    # CPU fusion is independent of the CUDA level. Disable only the end-to-end
    # composition so both routes use the same compressed descriptor.
    with monkeypatch.context() as patch:
        patch.setattr(make_model, "fused_energy_force_enabled", lambda: False)
        reference = _run_graph(model, dtype=torch.float32)
    # An autograd fallback cannot differentiate the energy in inference mode.
    with torch.inference_mode():
        actual = _run_graph(model, dtype=torch.float32)
    for key in (
        "energy",
        "energy_redu",
        "energy_derv_r",
        "energy_derv_c",
        "energy_derv_c_redu",
    ):
        torch.testing.assert_close(actual[key], reference[key])


def _spin_config(channels: int = 8) -> dict:
    config = _compressed_config(channels)
    config["descriptor"]["use_spin"] = [True, False]
    return config


@_GPU
@pytest.mark.parametrize("gate", [0.8, 0.0])  # active vs inactive spin gate
def test_compressed_spin_lowers_match_autograd(
    monkeypatch: pytest.MonkeyPatch,
    gate: float,
) -> None:
    """Both fused lowers reproduce the autograd magnetic force.

    The magnetic force is assembled from two halves that no other output
    exercises: the on-site gradient closes inside the node kernel, and the
    neighbour half is emitted per edge and reduced onto source nodes. Checking
    it against the autograd lower covers the fused generic composition and the
    compact canonical deployment path in the same comparison.

    The operator assembles the spin invariants without reading the branch
    gate, which the portable path applies to the calibrated block; compression
    carries it as a factor on the inverse deviation of those columns. A
    non-unit value is what makes this comparison check that fold, and the
    closed gate pins the case an affine mean-and-deviation fold could not
    express -- a trained gate may legitimately reach zero.
    """
    import numpy as np

    model = get_model(_spin_config()).to(env.DEVICE).eval()
    descriptor = model.get_descriptor()
    descriptor.spin.set_spin_reference(np.array([1.7, 1.0, 1.0]))
    with torch.no_grad():
        descriptor.spin.spin_gate.fill_(gate)
    graph, atype, spin = _sample(model)
    descriptor.enable_compression(min_nbor_dist=0.5)

    def lower() -> dict[str, torch.Tensor]:
        return model.forward_common_lower_graph(
            atype,
            graph.n_node,
            graph.n_node.clone(),
            graph.edge_index,
            graph.edge_vec,
            graph.edge_mask,
            destination_order=graph.destination_order,
            destination_row_ptr=graph.destination_row_ptr,
            source_order=graph.source_order,
            source_row_ptr=graph.source_row_ptr,
            destination_sorted=bool(graph.destination_sorted),
            spin=spin,
        )

    monkeypatch.setenv("DP_CUDA_INFER", "1")
    reference = lower()
    assert "energy_derv_r_mag" in reference
    monkeypatch.setenv("DP_CUDA_INFER", "2")
    fused = lower()
    for key in ("energy", "energy_redu", "energy_derv_r", "energy_derv_r_mag"):
        torch.testing.assert_close(fused[key], reference[key], atol=8e-6, rtol=1e-4)

    physical = int(graph.destination_row_ptr[-1])
    canonical = model.forward_lower_canonical_graph(
        atype,
        graph.n_node,
        graph.n_node.clone(),
        graph.edge_index[0][:physical].to(torch.int64).contiguous(),
        graph.edge_vec[:physical].contiguous(),
        graph.destination_row_ptr,
        graph.source_row_ptr,
        graph.source_order[:physical].to(torch.int64).contiguous(),
        do_atomic_virial=False,
        spin=spin,
    )
    # The canonical operator returns its fixed-point force sums in fp64.
    torch.testing.assert_close(
        canonical["force_mag"].reshape(-1, 3),
        reference["energy_derv_r_mag"].reshape(-1, 3),
        atol=8e-6,
        rtol=1e-4,
        check_dtype=False,
    )
    torch.testing.assert_close(
        canonical["force"].reshape(-1, 3),
        reference["energy_derv_r"].reshape(-1, 3),
        atol=8e-6,
        rtol=1e-4,
        check_dtype=False,
    )
