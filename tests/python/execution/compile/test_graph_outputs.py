# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check the traced graph's physical outputs and selected device operators."""

from unittest import (
    mock,
)

import pytest
import torch

from deepmd.dpmodel import (
    build,
)
from deepmd.execution.binding.outputs import (
    evaluate_graph_outputs,
)
from deepmd.execution.geometry.frames import (
    GraphInputs,
)
from deepmd.execution.kernels.dpa4.selection import (
    select_functions,
)
from deepmd.execution.kernels.matching.registration import (
    has_op,
)
from deepmd.execution.runtime.target import (
    is_nvidia,
    kernel_target,
)
from deepmd.execution.search.dense import (
    build_neighbor_graph,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.cases.data.seed import (
    GLOBAL_SEED,
)
from tests.cases.model_inputs.dpa4 import (
    dpa4_model_config,
)
from tests.cases.model_inputs.dpa4c import (
    _compressed_config,
)
from tests.cases.model_inputs.parameters import (
    perturb_parameters,
)
from tests.python.execution.graph_inputs.dpa1 import (
    dpa1_graph_model,
)
from tests.support.execution.edges import (
    validate_graph_csr_for_export,
)
from tests.support.execution.graph_outputs import (
    assert_graph_outputs,
)
from tests.support.execution.tracing import (
    graph_example,
    trace_graph,
)


def _graph_inputs(model: torch.nn.Module) -> GraphInputs:
    rng = torch.Generator(device=default_device()).manual_seed(GLOBAL_SEED)
    nloc = 6
    coord = (
        torch.rand(
            1, nloc, 3, dtype=torch.float64, device=default_device(), generator=rng
        )
        * 3.0
    )
    atype = torch.tensor(
        [[0, 1, 0, 1, 0, 1]], dtype=torch.int64, device=default_device()
    )
    box = (
        torch.eye(3, dtype=torch.float64, device=default_device()).reshape(1, 9) * 20.0
    )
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


def test_graph_export_rejects_false_canonical_claim() -> None:
    model = dpa1_graph_model(default_device()).eval()
    invalid = _graph_inputs(model)
    invalid.graph.destination_order = invalid.graph.destination_order.flip(0)
    with pytest.raises(ValueError, match="destination_order"):
        graph = invalid.graph
        validate_graph_csr_for_export(
            graph.edge_index,
            graph.edge_mask,
            graph.destination_order,
            graph.destination_row_ptr,
            graph.source_order,
            graph.source_row_ptr,
            invalid.atype.numel(),
            destination_sorted=True,
        )


@pytest.mark.parametrize("do_atomic_virial", [False, True])
def test_graph_export_public_keys(do_atomic_virial: bool) -> None:
    """The traced model translates internal derivatives to local physical outputs."""
    model = dpa1_graph_model(default_device()).eval()
    physical = _graph_inputs(model)
    gm = trace_graph(model, physical, do_atomic_virial=do_atomic_virial)
    out = gm(*physical.tensor_args(magnetic=False))

    assert "atom_energy" in out and "energy" in out and "force" in out
    assert "virial" in out
    assert "extended_force" not in out and "extended_virial" not in out
    assert ("atom_virial" in out) == do_atomic_virial

    eager = evaluate_graph_outputs(model, physical, do_atomic_virial=do_atomic_virial)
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


@pytest.mark.parametrize("path", ["triton", "unbound", "cuda"])
def test_prepare_bound_value_path_weights(
    monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    """Only a bound Triton value path without a CUDA convolution packs weights."""
    descriptor = build(dpa4_model_config()).eval().get_descriptor()
    from dataclasses import (
        replace,
    )

    layer = descriptor.blocks[0].so2_conv
    provider = mock.Mock(spec=["prepare_inference_weights"])
    selected = select_functions(descriptor, device=torch.device("cpu"))
    operation = replace(
        selected.layers[layer],
        triton_value_path=None if path == "unbound" else provider,
        cuda_conv_fn=object() if path == "cuda" else None,
    )
    operation.prepare_triton_weights(layer)
    if path == "triton":
        provider.prepare_inference_weights.assert_called_once_with()
    else:
        provider.prepare_inference_weights.assert_not_called()


CUDA_ONLY_OPS = (
    "dpa4_edge_radial",
    "dpa4_wigner_dense",
    "dpa4_grid_pair",
    "dpa4_zonal_scatter",
)


@pytest.mark.parametrize(
    ("backend", "env_exp"),
    [
        pytest.param("cpu", None, marks=pytest.mark.cpu_ci),
        pytest.param("cuda", None, marks=pytest.mark.cuda_ci),
        pytest.param("cuda", 5, marks=pytest.mark.cuda_ci),
        pytest.param("triton", None, marks=pytest.mark.cuda_ci),
    ],
)
def test_dpa4_export_matches_eager(
    monkeypatch: pytest.MonkeyPatch, backend: str, env_exp: int | None
) -> None:
    """Select operators for the target and replay dynamic graphs against eager CPU."""
    from deepmd.execution.kernels.matching.registration import (
        operator_available,
    )

    triton = backend == "triton"
    device = "cuda" if triton else backend
    if device == "cuda" and not (
        is_nvidia(default_device()) and torch.cuda.is_available()
    ):
        pytest.skip("requires an NVIDIA GPU")
    required_ops = (*CUDA_ONLY_OPS, "edge_force_virial")
    if triton:
        from deepmd.execution.kernels.device.nv.graph.triton_force import (
            FORCE_ASSEMBLY_TRITON_AVAILABLE,
        )

        if not FORCE_ASSEMBLY_TRITON_AVAILABLE:
            pytest.skip("Triton force assembly is unavailable")
    elif backend == "cuda":
        assert all(operator_available(op) for op in required_ops)

    levels = {"cpu": ("2", "1"), "cuda": ("0", "1"), "triton": ("1", "0")}
    triton_level, cuda_level = levels[backend]
    monkeypatch.setenv("DP_TRITON_INFER", triton_level)
    monkeypatch.setenv("DP_CUDA_INFER", cuda_level)
    monkeypatch.setenv("DP_CUTILE_INFER", "0")
    monkeypatch.setenv("DP_CUTE_INFER", "0")
    cpu = torch.device("cpu")
    config = dpa4_model_config()
    if not triton:
        config["descriptor"].update(precision="float32", channels=32, env_exp=env_exp)
        config["fitting_net"]["precision"] = "float32"
    target = torch.device(device)
    with kernel_target(cpu):
        model = build(config).cpu().eval()
        perturb_parameters(model, 105 if triton else 103)
        samples = [
            graph_example(model, nframes=1, nloc=n, dtype=torch.float64, device=cpu)
            for n in (6, 8)
        ]
        expected = [
            sample.evaluate(model, {}, do_atomic_virial=True) for sample in samples
        ]
    with kernel_target(target):
        selected = build(config).to(target).eval()
        selected.load_state_dict(model.state_dict())
        sample = graph_example(
            selected, nframes=2, nloc=7, dtype=torch.float64, device=target
        )
        traced = trace_graph(selected, sample, do_atomic_virial=True)
    targets = {str(node.target) for node in traced.graph.nodes}
    if triton:
        assert any("sezm_triton.edge_force_assembly" in target for target in targets)
    elif backend == "cuda":
        assert {f"deepmd.{op}.default" for op in required_ops} <= targets
    else:
        assert not any(op in name for op in CUDA_ONLY_OPS for name in targets)

    for sample, reference in zip(samples, expected, strict=True):
        assert reference["force"].abs().max() > 1e-6
        args = sample.tensor_args(magnetic=False)
        output = traced(*(t.to(target) if t is not None else None for t in args))
        assert all(value.device.type == device for value in output.values())
        actual = {key: value.cpu() for key, value in output.items()}
        assert all(torch.isfinite(value).all() for value in actual.values())
        assert actual["force"].abs().max() > 1e-6
        rtol, atol = (1e-10, 1e-10) if triton else (1e-4, 1e-5)
        torch.testing.assert_close(actual, reference, rtol=rtol, atol=atol)


def test_case_embedding_selects_available_fitting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An exported branch uses fused fitting when its forward and pullback exist."""
    monkeypatch.setenv("DP_CUDA_INFER", "1")
    # The fitting network of the compressed configuration is the one that the
    # fused operator evaluates; the descriptor stays uncompressed.
    config = _compressed_config()
    config["fitting_net"]["dim_case_embd"] = 3
    model = build(config).to(default_device()).eval()
    model.get_fitting_net().set_case_embd(1)
    sample = graph_example(
        model, nframes=2, nloc=7, dtype=torch.float32, device=default_device()
    )
    reference = evaluate_graph_outputs(model, sample, do_atomic_virial=True)
    model.get_fitting_net().fold_case_embedding()
    traced = trace_graph(model, sample, do_atomic_virial=True)
    targets = {str(node.target) for node in traced.graph.nodes}
    available = has_op("graph_fitting", default_device()) and has_op(
        "graph_fitting_backward", default_device()
    )
    assert ("deepmd.graph_fitting.default" in targets) is available
    assert_graph_outputs(traced(*sample.tensor_args(magnetic=False)), reference)


@pytest.mark.cuda_ci
@pytest.mark.parametrize("amp", [False, True])
def test_triton_operators_and_casts(monkeypatch: pytest.MonkeyPatch, amp: bool) -> None:
    """The target trace uses selected Triton operators or BF16 mixed precision."""
    from deepmd.execution.kernels.device.nv.launch.triton_operands import (
        TRITON_AVAILABLE,
    )

    if not (
        TRITON_AVAILABLE and is_nvidia(default_device()) and torch.cuda.is_available()
    ):
        pytest.skip("requires an NVIDIA GPU with Triton")
    target = torch.device("cuda", torch.cuda.current_device())
    monkeypatch.setenv("DP_CUTILE_INFER", "0")
    monkeypatch.setenv("DP_CUTE_INFER", "0")
    config = dpa4_model_config()
    config["descriptor"].update(
        precision="float32",
        channels=32,
        lmax=2,
        n_blocks=1,
        n_radial=8,
        n_atten_head=2,
        mixing_layers=2,
        s2_activation=[False, False],
        ffn_so3_grid=False,
    )
    config["fitting_net"]["precision"] = "float32"
    monkeypatch.setenv("DP_AMP_INFER", str(int(amp)))
    monkeypatch.setenv("DP_TRITON_INFER", "1")
    monkeypatch.setenv("DP_CUDA_INFER", "0")
    with kernel_target(target):
        model = build(config).to(target).eval()
        perturb_parameters(model, 107)
        sample = graph_example(
            model, nframes=1, nloc=6, dtype=torch.float64, device=target
        )
        reference = sample.evaluate(model, {}, do_atomic_virial=True)
        traced = trace_graph(model, sample, do_atomic_virial=True)
    if amp:
        assert any(
            isinstance(node.meta.get("val"), torch.Tensor)
            and node.meta["val"].dtype == torch.bfloat16
            for node in traced.graph.nodes
        )
    else:
        targets = {str(node.target) for node in traced.graph.nodes}
        assert {
            "sezm_triton.segment_softmax.default",
            "sezm_triton.gated_act.default",
            "sezm_triton.wigner_monomials.default",
        } <= targets
    output = traced(*sample.tensor_args(magnetic=False))
    assert all(torch.isfinite(value).all() for value in output.values())
    torch.testing.assert_close(
        output, reference, rtol=1e-3 if amp else 1e-4, atol=1e-3 if amp else 1e-5
    )
