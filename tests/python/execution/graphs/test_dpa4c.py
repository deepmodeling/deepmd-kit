# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4C graph batching, differentiation and compressed inference."""

from collections.abc import (
    Iterator,
)
from dataclasses import (
    replace,
)
from typing import (
    Any,
)
from unittest.mock import (
    Mock,
    patch,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel import (
    build,
)
from deepmd.execution.binding.outputs import (
    evaluate_graph_outputs,
)
from deepmd.execution.binding.vacuum import (
    fused_atom_bias,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.execution.kernels.dpa4c import (
    readout,
)
from deepmd.execution.kernels.dpa4c.availability import (
    ef_op_available,
)
from deepmd.execution.kernels.dpa4c.readout import (
    dpa4c_canonical_compress_energy_force,
)
from deepmd.execution.runtime.target import (
    is_nvidia,
)
from deepmd.tensors.device import (
    default_device,
)
from deepmd.tensors.dtypes import (
    interface_dtype,
)
from tests.cases.model_inputs.dpa4c import (
    _compressed_config,
    _config,
    activate_blocks,
    activate_charge_projection,
    native_spin_config,
)
from tests.python.execution.graph_inputs.dpa4c import (
    compact_sample,
)
from tests.support.execution.tracing import (
    graph_example,
)

_GPU = pytest.mark.skipif(
    not is_nvidia(default_device()) or not torch.cuda.is_available(),
    reason="requires an NVIDIA GPU",
)


def charge_states(reference: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Change the second frame alone."""
    neutral = reference.new_tensor([[0.0, 1.0], [0.0, 1.0]])
    mixed = neutral.clone()
    mixed[1] = reference.new_tensor([2.0, 3.0])
    return neutral, mixed


def _padded_batch() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    counts = (4, 7, 3)
    rng = np.random.default_rng(0)
    coord = np.zeros((len(counts), max(counts), 3))
    atype = np.full(coord.shape[:2], -1, dtype=np.int64)
    for i, count in enumerate(counts):
        coord[i, :count] = rng.uniform(0.0, 6.0, (count, 3))
        atype[i, :count] = rng.integers(0, 2, count)
    box = torch.eye(3, dtype=torch.float64, device=default_device()) * 10
    return (
        torch.tensor(coord, device=default_device()),
        torch.tensor(atype, device=default_device()),
        box.repeat(len(counts), 1, 1),
        torch.tensor(counts, device=default_device()),
    )


def test_ragged_padded_and_single_frames_agree() -> None:
    """Padding leaves real atom predictions unchanged and has exactly zero force."""
    model = build(_config()).to(default_device()).eval()
    generator = torch.Generator(device=default_device()).manual_seed(1234)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(std=0.1, generator=generator)

    coord, atype, box, counts = _padded_batch()
    real = atype >= 0
    with patch(
        "deepmd.execution.geometry.frames.evaluate_graph_outputs",
        wraps=evaluate_graph_outputs,
    ) as lower:
        padded = forward_graph(model, coord, atype, box=box.flatten(1))
    lower.assert_called_once()
    assert lower.call_args.args[1].atype.shape == (int(counts.sum()),)
    assert padded["force"].shape == coord.shape
    ragged = forward_graph(model, coord[real], atype[real], n_node=counts, box=box)
    torch.testing.assert_close(ragged["energy"], padded["energy"])
    torch.testing.assert_close(ragged["force"], padded["force"][real])
    assert (~real).any()
    assert not padded["force"][~real].any()
    for i, mask in enumerate(real):
        alone = forward_graph(
            model, coord[i, mask][None], atype[i, mask][None], box=box[i : i + 1]
        )
        torch.testing.assert_close(
            padded["energy"][i], alone["energy"][0], atol=1e-12, rtol=1e-12
        )
        torch.testing.assert_close(
            padded["force"][i, mask], alone["force"][0], atol=1e-12, rtol=1e-12
        )


def test_ragged_full_graph_validates_real_atoms_and_empty_frames() -> None:
    """Full-graph ragged calls reject negative types and preserve empty-frame offsets."""
    model = build(_config()).to(default_device()).eval()
    coord = torch.tensor(
        [[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [0.0, 1.5, 0.0]],
        dtype=torch.float64,
        device=default_device(),
    )
    placeholder = torch.tensor([0, -1, 1], dtype=torch.int64, device=default_device())
    counts = torch.tensor([2, 1], dtype=torch.int64, device=default_device())
    with pytest.raises(ValueError, match="real atoms only"):
        forward_graph(model, coord, placeholder, n_node=counts)

    real = torch.tensor([0, 1, 1], dtype=torch.int64, device=default_device())
    with_empty = torch.tensor([2, 0, 1], dtype=torch.int64, device=default_device())
    actual = forward_graph(model, coord, real, n_node=with_empty)
    first = forward_graph(model, coord[None, :2], real[None, :2])
    last = forward_graph(model, coord[None, 2:3], real[None, 2:3])
    expected_energy = torch.cat(
        (first["energy"], torch.zeros_like(first["energy"]), last["energy"])
    )
    expected_force = torch.cat((first["force"][0], last["force"][0]))
    torch.testing.assert_close(
        actual["energy"], expected_energy, atol=1e-12, rtol=1e-12
    )
    torch.testing.assert_close(actual["force"], expected_force, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("vacuum_ref", [False, True])  # isolated-atom reference
def test_compiled_lower_accepts_a_compacted_node_axis(vacuum_ref: bool) -> None:
    """One rectangular trace serves different node counts and force-loss gradients."""
    from deepmd.execution.binding.executor import (
        ModelExecutor,
    )

    config = _config()
    config["type_map"] = ["O", "H"]
    config["preset_out_bias"] = {"energy": {"O": -3.0, "H": 0.5}}
    config["descriptor"]["channels"] = 8
    config["descriptor"]["add_chg_spin_ebd"] = True
    config["descriptor"]["default_chg_spin"] = [0.0, 1.0]
    config["fitting_net"]["neuron"] = [8, 8]
    config["fitting_net"]["vacuum_ref"] = vacuum_ref
    model = build(config).to(default_device()).train()
    assert model.get_fitting_net().needs_vacuum_descriptor() == vacuum_ref
    compiled = ModelExecutor(model)

    coord, atype, box, counts = _padded_batch()
    # The first three atoms exist in every frame. This trace sees nine
    # real nodes; the padded and ragged calls below each contain fourteen.
    uniform = forward_graph(model, coord[:, :3], atype[:, :3], box, executor=compiled)
    reference = forward_graph(model, coord[:, :3], atype[:, :3], box)
    for name in ("energy", "force", "virial"):
        torch.testing.assert_close(uniform[name], reference[name])

    (key,) = compiled._graphs
    program = Mock(wraps=compiled._graphs[key])
    compiled._graphs[key] = program
    got = forward_graph(model, coord, atype, box, executor=compiled)
    expected = forward_graph(model, coord, atype, box)
    real = atype >= 0
    assert got["force"].shape == coord.shape
    assert not got["force"][~real].any()
    ragged = forward_graph(
        model, coord[real], atype[real], n_node=counts, box=box, executor=compiled
    )
    assert program.call_count == 2
    parameters = tuple(p for p in model.parameters() if p.requires_grad)

    def gradients(result: dict[str, torch.Tensor]) -> tuple[torch.Tensor | None, ...]:
        loss = result["energy"].sum() + result["force"].square().sum()
        return torch.autograd.grad(loss, parameters, allow_unused=True)

    expected_gradients = gradients(expected)
    for result, force in (
        (got, expected["force"]),
        (ragged, expected["force"][real]),
    ):
        torch.testing.assert_close(result["energy"], expected["energy"])
        torch.testing.assert_close(result["virial"], expected["virial"])
        torch.testing.assert_close(result["force"], force)
        torch.testing.assert_close(gradients(result), expected_gradients)


@pytest.fixture
def compile_counter(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    from torch._dynamo.testing import (
        CompileCounterWithBackend,
    )

    backend = CompileCounterWithBackend("aot_eager")
    compile_model = torch.compile

    def counted(*args: Any, **kwargs: Any) -> Any:
        kwargs.pop("options", None)
        kwargs["backend"] = backend
        return compile_model(*args, **kwargs)

    torch._dynamo.reset()
    monkeypatch.setattr(torch, "compile", counted)
    try:
        yield backend
    finally:
        torch._dynamo.reset()


def test_multiblock_compiled_lower_keeps_node_and_edge_axes_dynamic(
    compile_counter: Any,
) -> None:
    """Changing node and edge counts must not recompile the force-loss graph."""
    from deepmd.execution.binding.executor import (
        ModelExecutor,
    )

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
    model = build(config).to(default_device()).train()
    descriptor = model.get_descriptor()
    activate_blocks(descriptor)
    with torch.no_grad():
        descriptor.spin.spin_gate.fill_(0.8)
    compiled = ModelExecutor(model)
    parameters = tuple(p for p in model.parameters() if p.requires_grad)

    def gradients(
        result: dict[str, torch.Tensor], *, magnetic: bool
    ) -> tuple[torch.Tensor | None, ...]:
        loss = result["force_mag"].square().sum()
        if magnetic:
            return torch.autograd.grad(loss, descriptor.spin.parameters())
        loss = loss + result["energy"].square().sum() + result["force"].square().sum()
        return torch.autograd.grad(loss, parameters, allow_unused=True)

    rng = np.random.default_rng(13)
    # The first 5 x 4 nodes coincide with the fixed gram_index length.
    # The following batches vary the node count independently of that buffer.
    compile_counts = []
    for nframes, nloc, cell in ((5, 4, 3.2), (7, 5, 3.4), (11, 6, 3.6)):
        coord = torch.tensor(
            rng.uniform(0.0, cell, (nframes, nloc, 3)),
            dtype=torch.float64,
            device=default_device(),
        )
        atype = torch.tensor(
            rng.integers(0, 2, (nframes, nloc)),
            dtype=torch.long,
            device=default_device(),
        )
        box = torch.tensor(
            np.tile((np.eye(3) * cell).reshape(1, 9), (nframes, 1)),
            dtype=torch.float64,
            device=default_device(),
        )
        spin = torch.tensor(
            rng.normal(0.0, 1.0, (nframes, nloc, 3)),
            dtype=torch.float64,
            device=default_device(),
        )

        expected = forward_graph(model, coord, atype, box=box, spin=spin)
        got = forward_graph(model, coord, atype, box=box, spin=spin, executor=compiled)
        for key in ("energy", "force", "force_mag", "virial"):
            torch.testing.assert_close(got[key], expected[key])

        # Isolate magnetic supervision on the first batch. Nonmagnetic terms
        # in a joint objective can conceal a disconnected spin response.
        magnetic = not compile_counts
        reference = gradients(expected, magnetic=magnetic)
        if magnetic:
            assert expected["force_mag"].any()
            assert any(gradient.any() for gradient in reference)
        torch.testing.assert_close(gradients(got, magnetic=magnetic), reference)
        compile_counts.append(compile_counter.frame_count)

    assert compile_counts[0] > 0
    assert len(set(compile_counts)) == 1


def test_shared_weights_preserve_task_local_compiled_outputs() -> None:
    """Contact tables are live inputs, while a vacuum reference changes the trace."""
    from deepmd.execution.binding.executor import (
        ModelExecutor,
        share_task_graphs,
    )

    tasks = {}
    for key in ("base", "observed", "reference"):
        has_preset = key == "reference"
        config = _config()
        config["type_map"] = ["O", "H"]
        config["descriptor"].update(channels=8, lmax=2, contact_clamp=0.75)
        config["fitting_net"].update(neuron=[8, 8], dim_case_embd=3, vacuum_ref=True)
        if has_preset:
            config["preset_out_bias"] = {"energy": {"O": -3.0, "H": 0.5}}
        model = build(config).to(default_device()).train()
        assert model.get_fitting_net().vacuum_ref == has_preset
        if tasks:
            base = tasks["base"]
            model.get_descriptor().share_params(base.get_descriptor(), 0, resume=True)
            model.get_fitting_net().share_params(base.get_fitting_net(), 0, resume=True)
        tasks[key] = model

    coord = torch.tensor(
        [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=torch.float64,
        device=default_device(),
    )
    atype = torch.tensor([0, 1, 1], device=default_device())
    n_node = torch.tensor([3], device=default_device())
    executors = {key: ModelExecutor(model) for key, model in tasks.items()}
    share_task_graphs(executors)

    def evaluate(key: str) -> torch.Tensor:
        model = tasks[key]
        expected = forward_graph(model, coord, atype, n_node=n_node)
        actual = forward_graph(
            model, coord, atype, n_node=n_node, executor=executors[key]
        )
        for name in ("energy", "force", "virial"):
            torch.testing.assert_close(actual[name], expected[name])
        return actual["energy"].detach()

    baseline = evaluate("base")
    torch.testing.assert_close(evaluate("observed"), baseline)
    assert not torch.allclose(evaluate("reference"), baseline)
    cache = executors["base"]._graphs
    assert cache is executors["observed"]._graphs
    assert cache is not executors["reference"]._graphs
    (trace,) = cache.values()
    # Only the second task has observed three shorter O-H contacts.
    clamp = tasks["observed"].get_descriptor().contact_clamp
    types = torch.zeros(3, dtype=torch.long, device=default_device())
    clamp.observe(
        torch.tensor([0.21, 0.22, 0.23], dtype=torch.float64, device=default_device()),
        types,
        types + 1,
        types == 0,
        torch.arange(3, device=default_device()),
    )
    assert not torch.allclose(evaluate("observed"), baseline)
    torch.testing.assert_close(evaluate("base"), baseline)
    assert tuple(cache.values()) == (trace,)


def test_vacuum_descriptor_matches_reference_graph() -> None:
    """The isolated atoms are evaluated on the graph route, without padding.

    DPA4C reports an unbounded neighbor capacity, so a dense neighbor list of
    that width would hold one padded edge per slot and per type; the graph
    route holds no real edge. The result must equal the reference rows the
    training route appends to a real graph.
    """
    from deepmd.execution.search.dense import (
        build_neighbor_graph,
    )

    config = _config()
    config["type_map"] = ["O", "H"]
    config["preset_out_bias"] = {"energy": {"O": -3.0, "H": 0.5}}
    config["descriptor"].update({"channels": 8, "lmax": 2})
    config["fitting_net"].update({"neuron": [8, 8], "vacuum_ref": True})
    model = build(config).to(default_device()).eval()
    am = model.atomic_model
    assert am.fitting_net.needs_vacuum_descriptor()

    vacuum = am.vacuum_descriptor()
    assert vacuum.shape == (2, am.descriptor.get_dim_out())

    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.1, 0.2, -0.1], [-0.4, 0.9, 0.3]]],
        dtype=interface_dtype(torch),
        device=default_device(),
    )
    atype = torch.tensor([[0, 1, 1]], dtype=torch.long, device=default_device())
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


def test_full_graph_preserves_precision_and_magnetic_gradients() -> None:
    """The evaluation graph and direct inference share the physical input contract."""
    with torch.inference_mode():
        model = build(native_spin_config()).to(default_device()).eval()
    with torch.no_grad():
        model.get_descriptor().spin.spin_gate.fill_(1.0)
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.123456, 0.0, 0.0]]],
        dtype=torch.float32,
        device=default_device(),
    )
    atype = torch.tensor([[0, 1]], device=default_device())
    spin = torch.ones_like(coord)
    expected = forward_graph(model, coord, atype, spin=spin)
    with torch.inference_mode():
        direct = forward_graph(model, coord.clone(), atype.clone(), spin=spin.clone())
    assert expected["force"].any()
    assert expected["force_mag"].any()
    for key in ("energy", "atom_energy", "force", "force_mag", "virial"):
        assert not direct[key].requires_grad
        torch.testing.assert_close(direct[key], expected[key])


def test_graph_force_loss_trains_descriptor() -> None:
    model = build(_config()).to(default_device()).train()
    assert model.get_descriptor().uses_full_neighbors()
    inputs = graph_example(
        model, nframes=2, nloc=7, dtype=torch.float64, device=default_device()
    )
    result = evaluate_graph_outputs(model, inputs, do_atomic_virial=True)
    for key in ("energy", "energy_redu", "energy_derv_r", "energy_derv_c_redu"):
        assert torch.isfinite(result[key]).all(), key
    force = result["energy_derv_r"]
    assert force.any()
    force_loss = force.square().mean()
    parameters = tuple(
        p for p in model.get_descriptor().parameters() if p.requires_grad
    )
    force_grads = torch.autograd.grad(
        force_loss, parameters, allow_unused=True, retain_graph=True
    )
    live = [grad for grad in force_grads if grad is not None]
    assert all(torch.isfinite(grad).all() for grad in live)
    assert any(grad.any() for grad in live)
    # Parameters independent of coordinates can still train through energy.
    (force_loss + result["energy_redu"].square().mean()).backward()
    descriptor = model.get_descriptor()
    gradients = {
        name: parameter.grad for name, parameter in descriptor.named_parameters()
    }
    for name, gradient in gradients.items():
        assert gradient is not None, name
        assert torch.isfinite(gradient).all(), name


def test_linear_model_rejects_incompatible_neighborhoods() -> None:
    """A DPA3 quota cannot truncate a DPA4C term's full neighborhood."""
    from tests.cases.model_inputs.dpa3 import (
        EXCHANGE_CONFIG,
    )

    first = _compressed_config(32)
    first["descriptor"] = EXCHANGE_CONFIG["descriptor"].copy()
    with pytest.raises(ValueError, match=r"full neighbor list.*bounded"):
        build(
            {
                "type": "linear_ener",
                "type_map": first["type_map"],
                "models": [first, _compressed_config(32)],
                "weights": "mean",
            }
        )


@pytest.mark.cuda_ci
@_GPU
@pytest.mark.parametrize("index_dtype", [torch.uint32, torch.int64])
def test_canonical_atom_virial_sums_to_frame(
    monkeypatch: pytest.MonkeyPatch,
    index_dtype: torch.dtype,
) -> None:
    """The complete source CSR attributes the frame virial to its atoms."""
    monkeypatch.setenv("DP_CUDA_INFER", "2")
    model = build(_compressed_config(64)).to(default_device()).eval()
    inputs, graph = compact_sample(model)
    reference = inputs.evaluate(model, {}, do_atomic_virial=True)
    model.get_descriptor().enable_compression(min_nbor_dist=0.5)
    atomic = model.atomic_model
    _, _, _, virial, atom_virial, _, mask = dpa4c_canonical_compress_energy_force(
        atomic.descriptor,
        atomic.fitting_net,
        replace(graph, source=graph.source.to(index_dtype)),
        inputs.atype,
        fused_atom_bias(atomic, atomic),
    )
    torch.testing.assert_close(mask, reference["mask"].int())
    torch.testing.assert_close(
        atom_virial,
        reference["atom_virial"].unflatten(-1, (3, 3)),
        atol=8e-6,
        rtol=1e-4,
        check_dtype=False,
    )
    assert atom_virial.any()
    torch.testing.assert_close(
        atom_virial.reshape(-1, 3, 3).sum(0),
        virial.reshape(3, 3),
        atol=8e-6,
        rtol=1e-4,
        check_dtype=False,
    )


def test_charge_state_is_per_frame() -> None:
    """A change to the second frame's charge affects only its own energy."""
    config = _config()
    config["descriptor"]["add_chg_spin_ebd"] = True
    config["descriptor"]["default_chg_spin"] = [0.0, 1.0]
    model = build(config).to(default_device()).eval()
    activate_charge_projection(model)
    inputs = graph_example(
        model,
        nframes=2,
        nloc=7,
        dtype=torch.float64,
        device=default_device(),
    )

    neutral, mixed = (
        inputs._replace(charge_spin=state).evaluate(model, {})["energy"]
        for state in charge_states(inputs.charge_spin)
    )
    torch.testing.assert_close(neutral[0], mixed[0], atol=0, rtol=0)
    assert not torch.equal(neutral[1], mixed[1])


@pytest.mark.native_ci
@pytest.mark.skipif(
    not ef_op_available(),
    reason="the fused DPA4C energy-force operators are required",
)
@pytest.mark.parametrize("channels", [8, 64])
def test_compressed_level_two_matches_autograd(
    monkeypatch: pytest.MonkeyPatch,
    channels: int,
) -> None:
    """Compare the fused composition against differentiation on the same graph."""
    from deepmd.execution.binding import outputs as make_model

    model = build(_compressed_config(channels)).to(default_device()).eval()
    model.get_descriptor().enable_compression(min_nbor_dist=0.5)
    monkeypatch.setenv("DP_CUDA_INFER", "2")
    inputs = graph_example(
        model, nframes=2, nloc=7, dtype=torch.float32, device=default_device()
    )

    sliced = inputs._replace(atype=inputs.atype.int().repeat_interleave(2)[::2])

    # CPU fusion is independent of the CUDA level. Disable only the end-to-end
    # composition so both routes use the same compressed descriptor.
    with monkeypatch.context() as patch:
        patch.setattr(make_model, "fused_energy_force_enabled", lambda: False)
        reference = evaluate_graph_outputs(model, inputs, do_atomic_virial=True)
    # An autograd fallback cannot differentiate the energy in inference mode.
    with torch.inference_mode():
        for batch in (inputs, sliced):
            actual = evaluate_graph_outputs(model, batch, do_atomic_virial=True)
            for key in (
                "energy",
                "energy_redu",
                "energy_derv_r",
                "energy_derv_c",
                "energy_derv_c_redu",
            ):
                torch.testing.assert_close(actual[key], reference[key])


@pytest.mark.cuda_ci
@_GPU
@pytest.mark.parametrize("gate", [0.8, 0.0])  # active vs inactive spin gate
def test_compressed_spin_lowers_match_autograd(
    monkeypatch: pytest.MonkeyPatch,
    gate: float,
) -> None:
    """Match on-site and edge magnetic forces with active and closed spin gates."""
    assert ef_op_available(spin=True)
    config = _compressed_config()
    config["descriptor"]["use_spin"] = [True, False]
    model = build(config).to(default_device()).eval()
    descriptor = model.get_descriptor()
    descriptor.spin.set_spin_reference(np.array([1.7, 1.0, 1.0]))
    with torch.no_grad():
        descriptor.spin.spin_gate.fill_(gate)
    inputs, graph = compact_sample(model)
    spin = torch.randn(
        inputs.atype.numel(),
        3,
        dtype=torch.float32,
        device=default_device(),
        generator=torch.Generator(device=default_device()).manual_seed(32),
    )
    inputs = inputs._replace(spin=spin)
    descriptor.enable_compression(min_nbor_dist=0.5)

    with patch.object(
        readout,
        "dpa4c_graph_compress_energy_force",
        wraps=readout.dpa4c_graph_compress_energy_force,
    ) as operator:
        monkeypatch.setenv("DP_CUDA_INFER", "1")
        reference = evaluate_graph_outputs(model, inputs)
        operator.assert_not_called()
        if gate:
            assert reference["energy_derv_r_mag"].any()
        monkeypatch.setenv("DP_CUDA_INFER", "2")
        fused = evaluate_graph_outputs(model, inputs)
        operator.assert_called_once()
    for key in ("energy", "energy_redu", "energy_derv_r", "energy_derv_r_mag"):
        torch.testing.assert_close(fused[key], reference[key], atol=8e-6, rtol=1e-4)

    atomic = model.atomic_model
    _, _, force, _, atom_virial, force_mag, mask = (
        dpa4c_canonical_compress_energy_force(
            descriptor,
            atomic.fitting_net,
            replace(graph.without_source_csr(), source=graph.source.to(torch.int64)),
            inputs.atype,
            fused_atom_bias(atomic, atomic),
            spin=spin,
        )
    )
    assert not atom_virial.any()
    torch.testing.assert_close(mask, reference["mask"].int())
    # The canonical operator returns its fixed-point force sums in fp64.
    torch.testing.assert_close(
        force_mag.reshape(-1, 3),
        reference["energy_derv_r_mag"].reshape(-1, 3),
        atol=8e-6,
        rtol=1e-4,
        check_dtype=False,
    )
    torch.testing.assert_close(
        force.reshape(-1, 3),
        reference["energy_derv_r"].reshape(-1, 3),
        atol=8e-6,
        rtol=1e-4,
        check_dtype=False,
    )
