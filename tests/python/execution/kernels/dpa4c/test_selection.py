# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4C operator eligibility, schema validation and dispatch."""

import dataclasses
import math
from typing import (
    Any,
)

import pytest
import torch

from deepmd.execution.descriptors.dpa4c import (
    DescrptDPA4C,
)
from deepmd.execution.kernels.dpa4c.graph_compress import (
    all_shapes_available,
    build_compression_artifacts,
    cuda_shape_available,
    dpa4c_graph_compress_energy_force,
    ef_op_available,
    graph_operator_eligible,
    mega_eligible,
    op_available,
)

from .support import (
    _CPU,
    _GPU,
    _arguments,
    _build_descriptor,
    _build_graph,
    _energy_fitting,
    _restrict_scalar_rank,
    _with_spin,
)


@_CPU
def test_spin_descriptor_keeps_the_reference_path() -> None:
    """A spin-conditioned descriptor is declined rather than mis-evaluated.

    The CPU kernels carry no magnetic branch, so the decline has to come from
    the availability gate. Structural eligibility is unaffected: the tables
    still belong to the snapshot, which a CUDA host can consume.
    """
    with_spin = _build_descriptor(32, device="cpu", spin_mode="orbit")
    assert mega_eligible(with_spin)
    assert op_available()
    assert not op_available(spin=True)
    assert not ef_op_available(spin=True)


def _misaligned(tensor: torch.Tensor) -> torch.Tensor:
    """Return a copy of ``tensor`` that starts four bytes past its alignment."""
    storage = torch.zeros(tensor.numel() + 1, dtype=tensor.dtype, device=tensor.device)
    copy = storage[1:].view(tensor.shape)
    copy.copy_(tensor)
    return copy


@_GPU
@pytest.mark.parametrize("channels", [8, 64])
def test_operator_rejects_invalid_launch_inputs(channels: int) -> None:
    """Each malformed argument must fail its own validation before launch.

    The narrow descriptor reads the direct table only. The wide descriptor
    carries a low-rank table and its expansion, both subject to vector load
    alignment and shape constraints.
    """
    descriptor = _build_descriptor(channels)
    if channels == 64:
        _restrict_scalar_rank(descriptor, rank=32)
    graph, atype = _build_graph(descriptor, canonical=False)
    arguments = _arguments(descriptor, graph, atype)
    operator = torch.ops.deepmd.dpa4c_graph_compress
    slots = {
        arg.name: index
        for index, arg in enumerate(operator.default._schema.arguments[1:])
    }

    def reject(name: str, value: torch.Tensor | float, message: str) -> None:
        invalid = list(arguments)
        invalid[slots[name]] = value
        with pytest.raises(RuntimeError, match=message):
            operator(graph.edge_vec, *invalid)

    if channels == 8:
        table = arguments[slots["table"]]
        film = arguments[slots["pair_film"]]
        reject("atype", atype[:, None], "atype must be one-dimensional")
        reject("table_stride", math.nan, "table_stride must be positive and finite")
        reach = 1.01 * table.shape[0] * arguments[slots["table_stride"]]
        reject("table_max", reach, "table_max must cover rcut within")
        reject(
            "basis_table",
            torch.zeros_like(table),
            "8 channels admit no low-rank radial table",
        )
        reject("pair_film", _misaligned(film), "8-byte aligned")
        reject("pair_film", table.new_zeros(9, 4, 2), "PairFiLM")
        reject("readout_matrices", table.new_zeros(8, 5, 5), "invalid readout matrix")
        reject(
            "coupling_meta", table.new_zeros(1, 8, dtype=torch.int32), "degree triples"
        )
    else:
        basis_table = arguments[slots["basis_table"]]
        basis_matrix = arguments[slots["basis_matrix"]]
        reject(
            "basis_table",
            basis_table[:, 6:].contiguous(),
            "invalid low-rank radial table shape",
        )
        reject(
            "basis_matrix",
            basis_matrix[1:].contiguous(),
            "the low-rank expansion must have shape",
        )
        reject(
            "basis_table", basis_table[:0], "a low-rank expansion requires its table"
        )
        reject("basis_matrix", _misaligned(basis_matrix), "16-byte aligned")


@_GPU
def test_operator_rejects_unsupported_mode_rank() -> None:
    """An unsupported mode rank would overflow the shared mode cache."""
    descriptor = _build_descriptor(8, radial_modes=2)
    graph, atype = _build_graph(descriptor, canonical=False)
    arguments = list(_arguments(descriptor, graph, atype))
    table = arguments[5]
    channels = descriptor.channels
    # Three modes keep the table and cache shapes mutually consistent while
    # leaving the rank outside the compiled set.
    arguments[5] = torch.zeros(
        table.shape[0],
        6 * (channels + 3),
        dtype=torch.float32,
        device="cuda",
    )
    arguments[9] = torch.zeros(
        arguments[9].shape[0],
        channels,
        3,
        dtype=torch.float32,
        device="cuda",
    )
    with pytest.raises(RuntimeError, match="radial_modes must be"):
        torch.ops.deepmd.dpa4c_graph_compress(graph.edge_vec, *arguments)


@_GPU
def test_generic_compression_restores_input_dtype(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    descriptor = _build_descriptor(8)
    graph, atype = _build_graph(descriptor, canonical=False)
    graph64 = dataclasses.replace(graph, edge_vec=graph.edge_vec.to(torch.float64))
    descriptor.enable_compression(min_nbor_dist=0.5)
    monkeypatch.setenv("DP_CUDA_INFER", "0")
    reference = descriptor.call_graph(graph64, atype).invariant
    monkeypatch.setenv("DP_CUDA_INFER", "1")
    actual = descriptor.call_graph(graph64, atype).invariant
    assert actual.dtype == graph64.edge_vec.dtype
    torch.testing.assert_close(actual, reference, atol=3e-5, rtol=3e-5)


class _ExportModule(torch.nn.Module):
    def forward(
        self, edge_vec: torch.Tensor, *arguments: Any
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.ops.deepmd.dpa4c_graph_compress(edge_vec, *arguments)


@_GPU
@pytest.mark.parametrize("spin_mode", [None, "orbit", "exchange"])
def test_torch_export(spin_mode: str | None) -> None:
    descriptor = _build_descriptor(32, spin_mode=spin_mode)
    graph, atype = _build_graph(descriptor, canonical=False)
    arguments = _arguments(descriptor, graph, atype)
    if spin_mode is not None:
        arguments = _with_spin(arguments, torch.randn(atype.shape[0], 3, device="cuda"))
    module = _ExportModule().cuda().eval()
    exported = torch.export.export(
        module,
        (graph.edge_vec, *arguments),
        strict=False,
    )
    actual = exported.module()(graph.edge_vec, *arguments)
    reference = module(graph.edge_vec, *arguments)
    torch.testing.assert_close(actual, reference)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_fused_energy_force_refuses_ineligible_fitting() -> None:
    """The fused path must refuse a network the operator cannot represent.

    A layer timestep has no representation in the fused fitting operator,
    which would otherwise evaluate the network without it and return an
    energy that no reference path produces.
    """
    descriptor = _build_descriptor(8)
    graph, atype = _build_graph(descriptor, canonical=False)
    descriptor._set_compression(build_compression_artifacts(descriptor))
    fitting = _energy_fitting(descriptor, 64, resnet_dt=True)
    ownership = torch.ones(atype.shape[0], dtype=torch.bool, device="cuda")
    with pytest.raises(ValueError, match="cannot reproduce this network"):
        dpa4c_graph_compress_energy_force(
            descriptor,
            fitting,
            graph,
            atype,
            ownership,
            fitting.bias_atom_e[:, 0],
            atype.shape[0],
            True,
        )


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
    from deepmd.dpmodel.atomic_model.inner_potential import (
        InnerPotential,
    )

    descriptor = _build_descriptor(32, spin_mode="orbit" if spin_conditioned else None)
    graph, atype = _build_graph(descriptor, canonical=True)
    arguments = _arguments(descriptor, graph, atype)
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
    if spin_conditioned:
        arguments = _with_spin(
            arguments,
            torch.randn(atype.shape[0], 3, dtype=torch.float32, device="cuda"),
        )
    output, state = torch.ops.deepmd.dpa4c_graph_compress(
        graph.edge_vec,
        *arguments,
    )
    torch.library.opcheck(
        torch.ops.deepmd.dpa4c_graph_compress_backward.default,
        (torch.ones_like(output), state, graph.edge_vec, *arguments, *pair),
    )


@_GPU
def test_selective_compilation_preset_union_and_fallback() -> None:
    """Every official DPA4C preset is compiled regardless of DEEPMD_ENABLE_DPA4_ALL_SHAPES.

    Extended non-preset shapes match ``all_shapes_available()`` in both
    ``cuda_shape_available`` and ``graph_operator_eligible``, and a multi-block
    extended model emits an actionable diagnostic mentioning
    ``DEEPMD_ENABLE_DPA4_ALL_SHAPES=ON`` when compiled without extended shapes.
    """
    from deepmd.config.presets import (
        expand_model_preset,
    )
    from deepmd.execution.bindings.factory import (
        get_model,
    )
    from deepmd.execution.programs.contract import (
        CanonicalStatus,
        resolve_canonical_lower,
    )

    preset_cases: list[tuple[str, bool]] = [
        ("dpa4c-nano-v20260901", False),
        ("dpa4c-mini-v20260901", True),
        ("dpa4c-neo-v20260901", False),
        ("dpa4c-air-v20260901", True),
        ("dpa4c-plus-v20260901", False),
        ("dpa4c-mini-duo-v20260911", False),
        ("dpa4c-neo-duo-v20260911", True),
        ("dpa4c-air-duo-v20261111", False),
        ("dpa4c-plus-duo-v20261111", True),
    ]
    for preset, with_spin in preset_cases:
        raw: dict[str, Any] = {
            "preset": preset,
            "type_map": ["Fe", "O"],
            "descriptor": {"precision": "float32", "seed": 7},
            "fitting_net": {"precision": "float32", "seed": 7},
        }
        if with_spin:
            raw["spin"] = {"scheme": "native:orbit", "use_spin": [True, False]}
        model = get_model(expand_model_preset(raw)).to("cpu").eval()
        desc = model.atomic_model.fused_decomposition()[0].descriptor
        assert mega_eligible(desc), (preset, with_spin)
        assert cuda_shape_available(desc), (preset, with_spin)

    shape_fn = torch.ops.deepmd.dpa4c_shape_compiled
    for channels, lmax in ((8, 2), (32, 2), (64, 2), (64, 3), (128, 3)):
        for spin_mode in range(5):
            assert bool(shape_fn(channels, lmax, False, spin_mode)) is (spin_mode < 3)
        if channels >= 32:
            for spin_mode in (0, 1):
                assert shape_fn(channels, lmax, True, spin_mode)

    extended_enabled = torch.ops.deepmd.dpa4c_all_shapes_available()
    assert all_shapes_available() is extended_enabled
    assert bool(shape_fn(16, 4, False, 0)) is extended_enabled
    assert bool(shape_fn(16, 4, True, 0)) is extended_enabled
    assert bool(shape_fn(8, 2, True, 0)) is extended_enabled
    custom_single = DescrptDPA4C(
        rcut=3.0,
        ntypes=2,
        channels=16,
        lmax=4,
        n_radial=8,
        precision="float32",
        seed=7,
        type_map=["O", "H"],
    )
    assert mega_eligible(custom_single)
    assert cuda_shape_available(custom_single) is extended_enabled
    assert graph_operator_eligible(custom_single) is extended_enabled

    custom_duo = (
        get_model(
            {
                "type_map": ["O", "H"],
                "descriptor": {
                    "type": "dpa4c",
                    "rcut": [3.0, 2.5],
                    "n_blocks": 2,
                    "channels": 16,
                    "lmax": 4,
                    "n_radial": 8,
                    "precision": "float32",
                    "seed": 7,
                },
                "fitting_net": {
                    "type": "ener",
                    "neuron": [32, 32],
                    "activation_function": "silu",
                    "resnet_dt": False,
                    "precision": "float32",
                    "seed": 7,
                },
            }
        )
        .to("cpu")
        .eval()
    )
    route = resolve_canonical_lower(custom_duo, as_compressed=True)
    if extended_enabled:
        assert route.status is CanonicalStatus.SELECTED, route
    else:
        assert (
            route.status is CanonicalStatus.REJECTED
            and route.reason is not None
            and "DEEPMD_ENABLE_DPA4_ALL_SHAPES=ON" in route.reason
        ), route
