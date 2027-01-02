# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4C operator eligibility, schema validation and dispatch."""

import dataclasses
import math
from typing import (
    Any,
)

import pytest
import torch

from deepmd.dpmodel.descriptor.dpa4c.compression.profile import (
    supports_compression_profile,
)
from deepmd.dpmodel.descriptor.dpa4c.compression.tables import (
    build_compression_artifacts,
)
from deepmd.execution.kernels.device.nv.readout.dpa4c import (
    all_shapes_available,
    cuda_shape_available,
)
from deepmd.execution.kernels.dpa4c import (
    availability,
)
from deepmd.execution.kernels.dpa4c.availability import (
    ef_op_available,
    op_available,
)
from deepmd.execution.kernels.dpa4c.descriptor import (
    descriptor_supported,
)
from deepmd.execution.kernels.dpa4c.selection import (
    bind_descriptor,
    resolve_fused_energy_force,
)
from tests.python.execution.kernels.dpa4c.fixtures.graphs import (
    _build_graph,
    _canonical_cluster,
)
from tests.python.execution.kernels.dpa4c.fixtures.observations import (
    _CPU,
    _CPU_MARKS,
    _GPU,
    _GPU_MARKS,
    _compressed_call,
)
from tests.python.execution.kernels.dpa4c.fixtures.operands import (
    _arguments,
    _build_descriptor,
    _energy_fitting,
    _graph_slots,
    _moments,
    _restrict_scalar_rank,
)

pytestmark = pytest.mark.usefixtures("kernel_device")


@pytest.mark.native_cpu_ci
@_CPU
def test_spin_descriptor_keeps_the_reference_path() -> None:
    """CPU spin inference preserves the reference values and magnetic response."""
    with_spin = _build_descriptor(32, device="cpu", spin_mode="orbit")
    assert supports_compression_profile(with_spin)
    assert op_available()
    assert not op_available(spin=True)
    assert not ef_op_available(spin=True)
    graph, atype = _build_graph(with_spin, canonical=True)
    spin = _moments(len(atype), atype.device, seed=13).requires_grad_()

    def evaluate() -> tuple[torch.Tensor, torch.Tensor]:
        values = bind_descriptor(with_spin)(
            with_spin, graph, atype, spin=spin
        ).invariant
        (response,) = torch.autograd.grad(values.sum(), spin)
        return values, response

    reference = evaluate()
    assert torch.count_nonzero(reference[1]) > 0
    with_spin.enable_compression(0.5)
    torch.testing.assert_close(evaluate(), reference)


@pytest.mark.cpu_ci
@pytest.mark.parametrize(
    ("target", "cuda", "hip", "registered", "expected"),
    [
        ("cpu", "12.0", None, True, False),
        ("cuda", None, "6.0", True, False),
        ("cuda", "12.0", None, False, False),
        ("cuda", "12.0", None, True, True),
    ],
)
def test_spin_operator_requires_nvidia(
    monkeypatch: pytest.MonkeyPatch,
    target: str,
    cuda: str | None,
    hip: str | None,
    registered: bool,
    expected: bool,
) -> None:
    monkeypatch.setattr(torch.version, "cuda", cuda)
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(availability, "backend_device_type", lambda: target)
    monkeypatch.setattr(availability, "operator_available", lambda name: registered)
    assert op_available(spin=True) is expected
    assert ef_op_available(spin=True) is expected


@pytest.mark.cpu_ci
def test_extended_shapes_require_a_query(
    monkeypatch: pytest.MonkeyPatch, nvidia_target: torch.device
) -> None:
    from deepmd.execution.runtime.target import (
        kernel_target,
    )

    monkeypatch.setattr(availability, "operator_available", lambda name: True)
    with kernel_target(nvidia_target):
        for query in (lambda: True, None):
            monkeypatch.setattr(
                torch.ops.deepmd, "dpa4c_all_shapes_available", query, raising=False
            )
            assert all_shapes_available() is (query is not None)


def _misaligned(tensor: torch.Tensor) -> torch.Tensor:
    """Return a copy of ``tensor`` that starts four bytes past its alignment."""
    storage = torch.zeros(tensor.numel() + 1, dtype=tensor.dtype, device=tensor.device)
    copy = storage[1:].view(tensor.shape)
    copy.copy_(tensor)
    return copy


@pytest.mark.parametrize(
    ("device", "channels"),
    [
        pytest.param("cpu", 8, marks=_CPU_MARKS),
        pytest.param("cuda", 8, marks=_GPU_MARKS),
        pytest.param("cuda", 64, marks=_GPU_MARKS),
    ],
)
def test_operator_rejects_invalid_launch_inputs(device: str, channels: int) -> None:
    """Each malformed argument must fail its own validation before launch.

    The narrow descriptor reads the direct table only. The wide descriptor
    carries a low-rank table and its expansion, both subject to vector load
    alignment and shape constraints.
    """
    descriptor = _build_descriptor(channels, device=device)
    if channels == 64:
        _restrict_scalar_rank(descriptor, rank=32)
    graph, atype = _build_graph(descriptor, canonical=False)
    arguments = _arguments(descriptor, graph, atype)
    operator = torch.ops.deepmd.dpa4c_graph_compress
    slots = _graph_slots()

    def reject(name: str, value: torch.Tensor | float, message: str) -> None:
        invalid = list(arguments)
        invalid[slots[name]] = value
        with pytest.raises(RuntimeError, match=message):
            operator(graph.edge_vec, *invalid)

    if channels == 8:
        table = arguments[slots["table"]]
        film = arguments[slots["pair_film"]]
        for name, value in (
            ("table_stride", math.nan),
            ("degree_floor", 0.0),
            ("rcut", -1.0),
            ("eps", 1e-60),
        ):
            reject(name, value, f"{name} must be positive and finite")
        reject("eps", 1e-30, "squared eps")
        reach = 1.01 * table.shape[0] * arguments[slots["table_stride"]]
        reject("table_max", reach, "table_max must cover rcut within")
        reject("table_max", descriptor.rcut / 2, "table_max must cover rcut within")
        if device == "cpu":
            # A cached address may be reused through a different dtype view.
            operator(graph.edge_vec, *arguments)
            reject("table", table.view(torch.int32), "Float")
            return
        reject("atype", atype[:, None], "atype must be one-dimensional")
        reject(
            "basis_table",
            torch.zeros_like(table),
            "8 channels admit no low-rank radial table",
        )
        reject("pair_film", _misaligned(film), "8-byte aligned")
        reject("pair_film", table.new_zeros(9, 4, 2), "pair_film must have shape")
        reject(
            "readout_matrices",
            table.new_zeros(8, 5, 5),
            "readout_matrices must have shape",
        )
        reject(
            "coupling_meta",
            table.new_zeros(1, 8, dtype=torch.int32),
            "coupling_meta must have shape",
        )
    else:
        basis_table = arguments[slots["basis_table"]]
        basis_matrix = arguments[slots["basis_matrix"]]
        reject(
            "basis_table",
            basis_table[:, 6:].contiguous(),
            "basis_table must have shape",
        )
        reject(
            "basis_matrix",
            basis_matrix[1:].contiguous(),
            "basis_matrix must have shape",
        )
        reject(
            "basis_table", basis_table[:0], "a low-rank expansion requires its table"
        )
        reject("basis_matrix", _misaligned(basis_matrix), "16-byte aligned")


@pytest.mark.cuda_ci
@_GPU
def test_fused_inputs_validate_block_alignment_and_bias_width() -> None:
    """Contiguous block records need aligned loads and one bias per element."""
    from deepmd.execution.kernels.dpa4c.readout import (
        dpa4c_canonical_compress_energy_force,
    )

    descriptor = _build_descriptor(32, n_blocks=2)
    descriptor._set_compression(build_compression_artifacts(descriptor))
    _, graph, atype = _canonical_cluster(descriptor)
    fitting = _energy_fitting(descriptor)
    bias = fitting.bias_atom_e[:, 0]
    with pytest.raises(RuntimeError, match="one bias per type"):
        dpa4c_canonical_compress_energy_force(
            descriptor, fitting, graph, atype, bias[:1]
        )
    descriptor.compress_blocks = _misaligned(descriptor.compress_blocks)
    with pytest.raises(RuntimeError, match="blocks must be 16-byte aligned"):
        dpa4c_canonical_compress_energy_force(descriptor, fitting, graph, atype, bias)


@pytest.mark.cuda_ci
@_GPU
def test_operator_rejects_unsupported_mode_rank() -> None:
    """An unsupported mode rank would overflow the shared mode cache."""
    descriptor = _build_descriptor(8, radial_modes=2)
    graph, atype = _build_graph(descriptor, canonical=False)
    arguments = list(_arguments(descriptor, graph, atype))
    slots = _graph_slots()
    table = arguments[slots["table"]]
    channels = descriptor.channels
    # Three modes keep the table and cache shapes mutually consistent while
    # leaving the rank outside the compiled set.
    arguments[slots["table"]] = torch.zeros(
        table.shape[0],
        6 * (channels + 3),
        dtype=torch.float32,
        device="cuda",
    )
    arguments[slots["pair_mixing"]] = torch.zeros(
        arguments[slots["pair_mixing"]].shape[0],
        channels,
        3,
        dtype=torch.float32,
        device="cuda",
    )
    with pytest.raises(RuntimeError, match="radial_modes must be"):
        torch.ops.deepmd.dpa4c_graph_compress(graph.edge_vec, *arguments)


@pytest.mark.cuda_ci
@_GPU
def test_generic_compression_restores_input_dtype(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    descriptor = _build_descriptor(8)
    graph, atype = _build_graph(descriptor, canonical=False)
    graph64 = dataclasses.replace(graph, edge_vec=graph.edge_vec.to(torch.float64))
    descriptor.enable_compression(min_nbor_dist=0.5)
    monkeypatch.setenv("DP_CUDA_INFER", "0")
    reference = bind_descriptor(descriptor)(descriptor, graph64, atype).invariant
    monkeypatch.setenv("DP_CUDA_INFER", "1")
    with _compressed_call():
        actual = bind_descriptor(descriptor)(descriptor, graph64, atype).invariant
    assert actual.dtype == graph64.edge_vec.dtype
    torch.testing.assert_close(actual, reference, atol=3e-5, rtol=3e-5)


class _ExportModule(torch.nn.Module):
    def forward(
        self, edge_vec: torch.Tensor, *arguments: Any
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.ops.deepmd.dpa4c_graph_compress(edge_vec, *arguments)


@pytest.mark.cuda_ci
@_GPU
@pytest.mark.parametrize("spin_mode", [None, "orbit", "exchange"])
def test_torch_export(spin_mode: str | None) -> None:
    descriptor = _build_descriptor(32, spin_mode=spin_mode)
    graph, atype = _build_graph(descriptor, canonical=False)
    spin = None if spin_mode is None else _moments(len(atype), atype.device, seed=13)
    arguments = _arguments(descriptor, graph, atype, spin=spin)
    module = _ExportModule().cuda().eval()
    exported = torch.export.export(
        module,
        (graph.edge_vec, *arguments),
        strict=False,
    )
    actual = exported.module()(graph.edge_vec, *arguments)
    reference = module(graph.edge_vec, *arguments)
    torch.testing.assert_close(actual, reference)


@pytest.mark.cuda_ci
@_GPU
def test_fused_energy_force_refuses_ineligible_fitting() -> None:
    """The fused path must refuse a network the operator cannot represent.

    A layer timestep has no representation in the fused fitting operator,
    which would otherwise evaluate the network without it and return an
    energy that no reference path produces.
    """
    descriptor = _build_descriptor(8)
    graph, _ = _build_graph(descriptor, canonical=False)
    descriptor._set_compression(build_compression_artifacts(descriptor))
    fitting = _energy_fitting(descriptor, 64, resnet_dt=True)
    assert resolve_fused_energy_force(descriptor, fitting, graph) is None


@pytest.mark.cuda_ci
@_GPU
@pytest.mark.parametrize(
    ("spin_conditioned", "bridged"),
    [(False, False), (False, True), (True, False), (True, True)],
)
def test_backward_operator_satisfies_its_schema(
    spin_conditioned: bool,
    bridged: bool,
) -> None:
    """The backward operator declares four independent results.

    All four are unannotated, so any two of them sharing storage would be an
    alias the schema does not describe, which is undefined under
    functionalization. ``opcheck`` decides that mechanically, including on the
    spin-free path without a pair potential, where three of the four are
    absent and an allocation shared between them would otherwise go unnoticed.
    """
    from deepmd.dpmodel.composition.terms.inner_potential import (
        InnerPotential,
    )

    descriptor = _build_descriptor(32, spin_mode="orbit" if spin_conditioned else None)
    graph, atype = _build_graph(descriptor, canonical=True)
    pair = (
        (
            torch.as_tensor(
                InnerPotential(["O", "H"], precision="float32").pair_table,
                device="cuda",
            ),
            torch.ones(atype.shape[0], dtype=torch.float64, device="cuda"),
        )
        if bridged
        else (graph.edge_vec.new_empty(0),) * 2
    )
    spin = _moments(len(atype), atype.device, seed=13) if spin_conditioned else None
    arguments = _arguments(descriptor, graph, atype, spin=spin)
    edge = graph.edge_vec.double() if spin_conditioned else graph.edge_vec
    output, state = torch.ops.deepmd.dpa4c_graph_compress(edge, *arguments)
    torch.library.opcheck(
        torch.ops.deepmd.dpa4c_graph_compress_backward.default,
        (torch.ones_like(output), state, edge, *arguments, *pair),
    )


@_GPU
@pytest.mark.parametrize(
    "extended",
    [
        pytest.param(False, id="presets", marks=pytest.mark.cuda_default_ci),
        pytest.param(True, id="all-shapes", marks=pytest.mark.cuda_ci),
    ],
)
def test_selective_compilation_preset_union_and_fallback(
    extended: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Official presets always run, while optional widths can use tensor tables."""
    from deepmd import (
        execution,
    )
    from deepmd.dpmodel import (
        build,
    )
    from deepmd.dpmodel.definition.presets import (
        MODEL_PRESETS,
        expand_model_preset,
    )
    from deepmd.tensors.device import (
        default_device,
    )
    from tests.cases.model_inputs.dpa4c import (
        _compressed_config,
    )

    shapes = {
        (definition["channels"], definition["lmax"], definition.get("n_blocks", 1))
        for config in MODEL_PRESETS.values()
        if (definition := config["descriptor"])["type"] == "dpa4c"
    }
    assert shapes
    shape_fn = torch.ops.deepmd.dpa4c_shape_compiled
    for channels, lmax, blocks in shapes:
        for mode in range(5):
            assert bool(shape_fn(channels, lmax, blocks > 1, mode)) is (mode < 3)

    # Cover each generation of radial, density and readout settings.
    for preset, with_spin in (
        ("dpa4c-nano-v20260901", False),
        ("dpa4c-neo-duo-v20260911", True),
        ("dpa4c-air-duo-v20261111", False),
        ("dpa4c-plus-duo-v20261111", True),
    ):
        raw: dict[str, Any] = {
            "preset": preset,
            "type_map": ["Fe", "O"],
            "descriptor": {"precision": "float32", "seed": 7},
            "fitting_net": {"precision": "float32", "seed": 7},
        }
        if with_spin:
            raw["spin"] = {"scheme": "native:orbit", "use_spin": [True, False]}
        model = build(expand_model_preset(raw)).to("cpu").eval()
        desc = model.atomic_model.fused_decomposition()[0].descriptor
        assert supports_compression_profile(desc), (preset, with_spin)
        assert cuda_shape_available(desc), (preset, with_spin)

    if all_shapes_available() is not extended:
        pytest.skip("The loaded library targets a different DPA4C shape set")
    assert torch.ops.deepmd.dpa4c_all_shapes_available() is extended
    assert bool(shape_fn(16, 4, False, 0)) is extended
    assert bool(shape_fn(16, 4, True, 0)) is extended
    assert bool(shape_fn(8, 2, True, 0)) is extended
    custom = _compressed_config(16)
    custom["type_map"] = ["O", "H"]
    custom["descriptor"].update(lmax=4, rcut=3.0, seed=7)
    custom["fitting_net"]["seed"] = 7
    custom_single = build(custom).cpu().eval().atomic_model.descriptor
    assert supports_compression_profile(custom_single)
    assert cuda_shape_available(custom_single) is extended
    assert descriptor_supported(custom_single) is extended

    custom["descriptor"].update(n_blocks=2, rcut=[3.0, 2.5])
    monkeypatch.setenv("DP_CUDA_INFER", "2")
    custom_duo = build(custom).to(default_device()).eval()
    custom_duo.atomic_model.enable_compression(0.5)
    bound = execution.bind(
        custom_duo,
        execution.Request(("energy", "force")),
        execution.Target(default_device()),
    )
    assert (bound.kernel is not None) is extended
    assert not bound.operators
