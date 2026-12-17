# SPDX-License-Identifier: LGPL-3.0-or-later
"""Model-level freeze test for the DPA4/SeZM energy model.

A DPA4 model is a message-passing GNN (``has_message_passing() == True``),
and cross-rank ghost-feature exchange is implemented ONLY on the
NeighborGraph lower: it carries a real per-layer ``border_op`` exchange
(``has_message_passing_across_ranks()`` is True). The dense (nlist) lower's
``call`` adapter still raises on ``comm_dict`` (``dense_lower_supports_comm()``
is False), so ``deserialize_to_file`` embeds the ``forward_lower_with_comm``
sidecar for the ``"graph"`` kind only; the ``"nlist"`` kind stays a SINGLE
compiled artifact and multi-rank inference on it must fail fast at the C++
dispatch instead of silently skipping the exchange.

Task 8 parametrizes the freeze over ``lower_kind``: ``"auto"`` resolves to
``"graph"`` (``_resolve_lower_kind`` sees ``model_uses_graph_lower() is
True``, and the compact canonical lower serves single-precision descriptors
alone, not this double-precision model), while ``"nlist"`` stays reachable
for back-compat. This test verifies, per ``lower_kind``:
  1. The .pt2 archive is produced and the with-comm artifact is PRESENT for
     the ``"graph"`` kind (cross-rank exchange) and ABSENT for the
     ``"nlist"`` kind (dense lower is comm-less).
  2. ``metadata.json`` carries the correct ``type_map``/``rcut``,
     ``has_message_passing: true``, kind-conditional ``has_comm_artifact``,
     and ``lower_input_kind == expected_input_kind``; the graph kind
     additionally carries ``graph_edge_dtype``.
  3. The regular artifact loads via ``aoti_load_package``.
  4. The loaded artifact reproduces the eager model: the ``"nlist"`` kind
     against ``forward_common_lower`` (dense ABI, fp64 AOTI parity, rtol
     1e-10); the ``"graph"`` kind against ``forward_common_lower_graph``
     (NeighborGraph ABI, same tolerance).
"""

from __future__ import (
    annotations,
)

import copy
import json
import os
import zipfile
from typing import (
    TYPE_CHECKING,
)

import numpy as np
import pytest
import torch

# Note: registration of the deepmd_export::border_op opaque wrapper (needed by
# the with-comm artifact) happens inside ``deserialize_to_file`` via
# ``ensure_comm_registered()``; no explicit comm import is required here.
from deepmd.pt_expt.model.ener_model import (
    _translate_energy_keys,
)
from deepmd.pt_expt.model.get_model import (
    get_model,
)
from deepmd.pt_expt.model.model import (
    BaseModel,
)
from deepmd.pt_expt.utils import env as _env
from deepmd.pt_expt.utils.serialization import (
    _dpa4_kernel_level_defaults,
    _make_sample_inputs,
    _trace_and_export,
    _trace_and_export_impl,
    build_synthetic_graph_inputs,
    deserialize_to_file,
)

from ...dpa4_fixtures import (
    dpa4_model_config,
    four_atom_spin_inputs,
    jitter_zero_arrays,
)
from .test_dpa4_native_spin import (
    NATIVE_SPIN_CONFIG,
    _build_native_spin_model_cpu,
)

if TYPE_CHECKING:
    from pathlib import (
        Path,
    )


def _to_artifact_device(*tensors: torch.Tensor | None) -> tuple:
    """Move sample tensors to the AOTI artifact's compile device.

    ``deserialize_to_file`` runs ``move_to_device_pass(exported, _env.DEVICE)``
    before AOTI compile, so a CUDA box produces a CUDA-only artifact; feeding
    it CPU tensors triggers an illegal-memory-access at the AOTI boundary.
    The eager reference stays on CPU untouched -- only the artifact call
    needs the move. ``None`` placeholders (unset fparam/aparam/charge_spin)
    pass through unchanged.
    """
    return tuple(t if t is None else t.to(_env.DEVICE) for t in tensors)


# Small fp64 DPA4 config (channels 16, n_radial 8, lmax 2, mmax 1,
# n_blocks 2) — large enough to exercise the SO(2)/SO(3) + attention +
# embedding paths that previously specialized ``nloc`` during export, but
# small enough to keep the AOTInductor compile time bounded.
_DPA4_CONFIG = dpa4_model_config()


# DPA4 operators that exist only as CUDA kernels, so a CPU graph must not
# select any of them and a CUDA graph must select all of them.
#
# ``edge_force_virial`` is deliberately absent: it ships a CPU kernel
# (``source/op/pt/cpu/edge_force_virial_cpu.cc``) alongside the CUDA one, so a
# CPU graph selecting it is the intended behaviour rather than a leak.
CUDA_ONLY_OPS = (
    "dpa4_edge_radial",
    "dpa4_wigner_dense",
    "dpa4_grid_pair",
    "dpa4_zonal_scatter",
)


@pytest.mark.skipif(
    os.environ.get("CI") == "true",
    reason="AOTInductor compilation is exercised locally.",
)
@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("bridging", ["none", "zbl"])
def test_o3_freeze_roundtrip(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    native: bool,
    bridging: str,
) -> None:
    """The graph freeze route preserves inversion through the public inference API."""
    from deepmd.infer import (
        DeepPot,
    )
    from deepmd.pt_expt.entrypoints.main import (
        freeze,
    )
    from deepmd.pt_expt.train.wrapper import (
        ModelWrapper,
    )

    monkeypatch.setattr(_env, "DEVICE", torch.device("cpu"))
    config = copy.deepcopy(NATIVE_SPIN_CONFIG)
    if not native:
        config.pop("spin")
    config["bridging_method"] = bridging
    config["descriptor"].update(
        parity=True,
        channels=8,
        l_schedule=[1, 2],
        ffn_so3_grid=True,
        so3_readout="mlp",
        readout_layers=2,
    )
    model = get_model(config).to("cpu").eval()
    generator = torch.Generator().manual_seed(547)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(
                0.05
                * torch.randn(
                    parameter.shape,
                    generator=generator,
                    dtype=parameter.dtype,
                    device="cpu",
                )
            )
    wrapper = ModelWrapper(model, model_params=copy.deepcopy(config))
    checkpoint = tmp_path / "o3.pt"
    output = tmp_path / "o3.pt2"
    torch.save({"model": wrapper.state_dict()}, checkpoint)
    freeze(str(checkpoint), str(output), lower_kind="graph", with_comm=False)
    potential = DeepPot(str(output))
    coord, atype, spin, _ = four_atom_spin_inputs()
    args = (
        (torch.from_numpy(atype), torch.from_numpy(spin))
        if native
        else (torch.from_numpy(atype),)
    )
    reference = model(torch.from_numpy(coord), *args)
    assert reference["force"].abs().max() > 1e-8
    kwargs = {"spin": spin} if native else {}
    original = potential.eval(coord, None, atype[0], **kwargs)
    inverted = potential.eval(-coord, None, atype[0], **kwargs)
    for index, key, sign in (
        (0, "energy", 1),
        (1, "force", -1),
        (2, "virial", 1),
    ):
        np.testing.assert_allclose(
            original[index].reshape(-1),
            reference[key].detach().numpy().reshape(-1),
            atol=2e-9,
            rtol=2e-9,
        )
        np.testing.assert_allclose(
            inverted[index], sign * original[index], atol=2e-9, rtol=2e-9
        )
    if native:
        assert reference["force_mag"].abs().max() > 1e-8
        np.testing.assert_allclose(
            original[3].reshape(-1),
            reference["force_mag"].detach().numpy().reshape(-1),
            atol=2e-9,
            rtol=2e-9,
        )
        np.testing.assert_allclose(inverted[3], original[3], atol=2e-9, rtol=2e-9)


@pytest.mark.parametrize(
    "cutoffs,l_schedule",
    [
        ([2.5, 4.0], [1, 2]),
        ([4.0, 2.5], [1, 2]),
        # three distinct compact edge axes: 6, 8 and 10 edges at the first scale
        ([2.5, 3.5, 4.0], [1, 1, 2]),
    ],
)
def test_block_cutoff_freeze_roundtrip(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    cutoffs: list[float],
    l_schedule: list[int],
) -> None:
    """Graph archives preserve cutoff schedules and energy-force-virial values."""
    from deepmd.infer import (
        DeepPot,
    )
    from deepmd.pt_expt.entrypoints.main import (
        freeze,
    )
    from deepmd.pt_expt.train.wrapper import (
        ModelWrapper,
    )

    monkeypatch.setattr(_env, "DEVICE", torch.device("cpu"))
    config = copy.deepcopy(_DPA4_CONFIG)
    config["descriptor"].update(
        rcut=cutoffs,
        l_schedule=l_schedule,
        n_blocks=len(cutoffs),
        channels=8,
        n_radial=4,
        mixing_layers=1,
        density_floor=8.0,
        edge_norm=False,
    )
    model = get_model(config).to("cpu").eval()
    generator = torch.Generator().manual_seed(131)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(
                0.03
                * torch.randn(
                    parameter.shape, generator=generator, dtype=parameter.dtype
                )
            )
    wrapper = ModelWrapper(model, model_params=copy.deepcopy(config))
    checkpoint, archive = tmp_path / "cutoffs.pt", tmp_path / "cutoffs.pt2"
    torch.save({"model": wrapper.state_dict()}, checkpoint)
    freeze(str(checkpoint), str(archive), lower_kind="graph", with_comm=False)
    with zipfile.ZipFile(archive) as package:
        metadata = json.loads(package.read("model/extra/metadata.json"))
        assert metadata["rcut"] == max(cutoffs)
        assert metadata["lower_input_kind"] == "graph"
        definition = json.loads(package.read("model/extra/model_def_script.json"))
        assert definition["descriptor"]["rcut"] == cutoffs
    potential = DeepPot(str(archive))
    coord = np.array(
        [[[0, 0, 0], [1.2, 0.3, 0.2], [3.2, 0.2, 0.4], [5.1, 0.3, 0.5]]],
        dtype=np.float64,
    )
    atype = np.array([[0, 1, 0, 1]], dtype=np.int64)
    for scale in (1.0, 1.3, 4.0):
        positions = coord * scale
        reference = model(torch.from_numpy(positions), torch.from_numpy(atype))
        result = potential.eval(positions, None, atype[0])
        for index, key in enumerate(("energy", "force", "virial")):
            np.testing.assert_allclose(
                result[index].reshape(-1),
                reference[key].detach().numpy().reshape(-1),
                rtol=2e-9,
                atol=2e-9,
            )


@pytest.mark.parametrize("explicit", [None, "0", "1"])  # unset or user-selected
def test_freeze_kernel_levels_default_to_the_fused_convolution(
    monkeypatch: pytest.MonkeyPatch, explicit: str | None
) -> None:
    """A freeze binds the fused convolution unless the user selects a level."""
    for name in ("DP_TRITON_INFER", "DP_CUDA_INFER"):
        monkeypatch.delenv(name, raising=False)
    if explicit is not None:
        monkeypatch.setenv("DP_CUDA_INFER", explicit)
    with _dpa4_kernel_level_defaults():
        assert os.environ["DP_CUDA_INFER"] == (explicit or "2")
        assert os.environ["DP_TRITON_INFER"] == "2"
    assert os.environ.get("DP_CUDA_INFER") == explicit
    assert "DP_TRITON_INFER" not in os.environ


def test_graph_export_sort_compaction_large_axis(tmp_path: Path) -> None:
    """Sort profitability cannot cap a subsequent compact graph axis at int16."""
    from deepmd.pt.utils.compile_compat import (
        patch_inductor_stable_sort_fallback,
    )

    class SortedCompact(torch.nn.Module):
        def forward(self, values: torch.Tensor) -> tuple[torch.Tensor]:
            order = torch.argsort(values[:, 0], stable=True)
            ordered = values.index_select(0, order)
            indices = torch.nonzero(ordered[:, 1] > 0).flatten()
            compact = ordered.index_select(0, indices)
            return (compact.square().sum().reshape(1),)

    module = SortedCompact()
    sample = torch.ones((31, 2))
    patch_inductor_stable_sort_fallback()
    exported = torch.export.export(
        module, (sample,), dynamic_shapes=({0: torch.export.Dim("edges", min=2)},)
    )
    package = torch._inductor.aoti_compile_and_package(
        exported,
        package_path=str(tmp_path / "compact.pt2"),
        inductor_configs={"triton.persistent_reductions": False},
    )
    loaded = torch._inductor.aoti_load_package(package)
    for size in (17, 40_000):
        values = torch.ones((size, 2))
        torch.testing.assert_close(loaded(values)[0], module(values)[0])


@pytest.mark.parametrize(("with_comm", "atoms_per_frame"), [(False, 127), (True, 7)])
def test_dpa4_cuda_aoti_trace_sample(
    monkeypatch: pytest.MonkeyPatch, with_comm: bool, atoms_per_frame: int
) -> None:
    """Inspect the real graph inputs at the trace boundary; no GPU compiler needed."""
    config = copy.deepcopy(_DPA4_CONFIG)
    config["descriptor"].update(kmax=0, precision="float32")
    config["fitting_net"]["precision"] = "float32"
    monkeypatch.setattr(_env, "DEVICE", torch.device("cpu"))
    # The trace is intercepted before any border operator is used.
    monkeypatch.setattr(
        "deepmd.pt_expt.utils.comm.ensure_comm_registered", lambda: None
    )
    model = get_model(config)
    method = "forward_lower_graph_exportable" + ("_with_comm" if with_comm else "")

    class SampleCaptured(Exception):
        pass

    def inspect_sample(self, atype, n_node, *args, **kwargs):
        assert atype.numel() == n_node.numel() * atoms_per_frame
        raise SampleCaptured

    monkeypatch.setattr(type(model), method, inspect_sample)
    with pytest.raises(SampleCaptured):
        _trace_and_export_impl(
            {"model": model.serialize()},
            lower_kind="graph",
            aoti=True,
            target_device=torch.device("cuda"),
            with_comm_dict=with_comm,
        )


def test_dpa4_fp32_cpu_export_runs_without_cuda_only_ops(monkeypatch) -> None:
    """CPU tracing suppresses GPU-only DPA4 paths and preserves dynamic replay."""
    try:
        import deepmd.pt.cxx_op  # noqa: F401
    except ImportError:
        pass

    monkeypatch.setenv("DP_TRITON_INFER", "2")
    monkeypatch.setenv("DP_CUDA_INFER", "1")
    monkeypatch.setenv("DP_CUTILE_INFER", "0")
    monkeypatch.setenv("DP_CUTE_INFER", "0")
    monkeypatch.setattr(_env, "DEVICE", torch.device("cpu"))
    config = copy.deepcopy(_DPA4_CONFIG)
    config["descriptor"]["precision"] = "float32"
    config["fitting_net"]["precision"] = "float32"
    model = get_model(config).to("cpu").eval()

    lower = _trace_and_export(
        {"model": model.serialize()},
        lower_kind="graph",
        do_atomic_virial=True,
    )
    targets = {str(node.target) for node in lower.program.graph_module.graph.nodes}
    assert all(not any(op in target for target in targets) for op in CUDA_ONLY_OPS)

    sample = build_synthetic_graph_inputs(
        model,
        e_max=None,
        nframes=1,
        nloc=6,
        dtype=torch.float64,
        device=torch.device("cpu"),
    )
    output = lower.program.module()(*sample)
    assert output
    assert all(
        value is None or bool(torch.isfinite(value).all()) for value in output.values()
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("env_exp", [None, 5])
def test_dpa4_fp32_cuda_export_runs_with_fast_ops(
    monkeypatch: pytest.MonkeyPatch, env_exp: int | None
) -> None:
    """CPU tracing preserves the CUDA fast operators for a CUDA target."""
    try:
        import deepmd.pt.cxx_op  # noqa: F401
    except ImportError:
        pytest.skip("DeePMD-kit CUDA operators are unavailable")
    from deepmd.pt_expt.kernels import (
        edge_force_virial,
    )
    from deepmd.pt_expt.kernels.cuda.dpa4 import (
        edge_radial,
        grid_pair,
        wigner_dense,
        zonal_scatter,
    )

    if not all(
        module.op_available()
        for module in (
            edge_force_virial,
            edge_radial,
            grid_pair,
            wigner_dense,
            zonal_scatter,
        )
    ):
        pytest.skip("The DPA4 CUDA operator set is incomplete")

    monkeypatch.setenv("DP_TRITON_INFER", "0")
    monkeypatch.setenv("DP_CUDA_INFER", "1")
    monkeypatch.setenv("DP_CUTILE_INFER", "0")
    monkeypatch.setenv("DP_CUTE_INFER", "0")
    monkeypatch.setattr(_env, "DEVICE", torch.device("cpu"))
    config = copy.deepcopy(_DPA4_CONFIG)
    config["descriptor"]["precision"] = "float32"
    config["descriptor"]["channels"] = 32
    config["descriptor"]["env_exp"] = env_exp
    config["fitting_net"]["precision"] = "float32"
    model = get_model(config).to("cpu").eval()
    data = {"model": model.serialize()}
    data["model"] = jitter_zero_arrays(data["model"], np.random.default_rng(103))

    monkeypatch.setattr(_env, "DEVICE", torch.device("cuda"))
    lower = _trace_and_export(
        data,
        lower_kind="graph",
        do_atomic_virial=True,
    )
    targets = {str(node.target) for node in lower.program.graph_module.graph.nodes}
    required_ops = (
        "dpa4_edge_radial",
        "dpa4_wigner_dense",
        "dpa4_grid_pair",
        "dpa4_zonal_scatter",
        "edge_force_virial",
    )
    assert all(any(op in target for target in targets) for op in required_ops)

    sample = build_synthetic_graph_inputs(
        model,
        e_max=None,
        nframes=1,
        nloc=6,
        dtype=torch.float64,
        device=torch.device("cuda"),
    )
    output = lower.program.module()(*sample)
    assert all(
        value is None or bool(torch.isfinite(value).all()) for value in output.values()
    )
    assert torch.max(torch.abs(output["force"])).item() > 1e-6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_dpa4_triton_force_assembly_survives_cpu_trace(monkeypatch) -> None:
    """A Triton-only CUDA target keeps force assembly through the CPU trace."""
    from deepmd.pt_expt.kernels.triton.sezm.force_assembly import (
        FORCE_ASSEMBLY_TRITON_AVAILABLE,
    )

    if not FORCE_ASSEMBLY_TRITON_AVAILABLE:
        pytest.skip("Triton force assembly is unavailable")

    monkeypatch.setenv("DP_TRITON_INFER", "1")
    monkeypatch.setenv("DP_CUDA_INFER", "0")
    monkeypatch.setenv("DP_CUTILE_INFER", "0")
    monkeypatch.setenv("DP_CUTE_INFER", "0")
    monkeypatch.setattr(_env, "DEVICE", torch.device("cpu"))
    model = get_model(copy.deepcopy(_DPA4_CONFIG)).to("cpu").eval()
    data = {"model": model.serialize()}
    data["model"] = jitter_zero_arrays(data["model"], np.random.default_rng(105))

    monkeypatch.setattr(_env, "DEVICE", torch.device("cuda"))
    lower = _trace_and_export(
        data,
        lower_kind="graph",
        do_atomic_virial=True,
    )
    targets = {str(node.target) for node in lower.program.graph_module.graph.nodes}
    assert any("sezm_triton.edge_force_assembly" in target for target in targets)

    sample = build_synthetic_graph_inputs(
        model,
        e_max=None,
        nframes=1,
        nloc=6,
        dtype=torch.float64,
        device=torch.device("cuda"),
    )
    output = lower.program.module()(*sample)
    assert all(
        value is None or bool(torch.isfinite(value).all()) for value in output.values()
    )
    assert torch.max(torch.abs(output["force"])).item() > 1e-6


@pytest.mark.skipif(
    os.environ.get("CI") == "true",
    reason="AOTInductor compile is slow (minutes); run locally only by default.",
)
@pytest.mark.parametrize(
    "target_device",
    [
        pytest.param(torch.device("cpu"), id="cpu"),
        pytest.param(torch.device("cuda"), id="cuda"),
    ],
)
@pytest.mark.parametrize(
    "env_exp",
    [pytest.param(None, id="double_envelope"), pytest.param(5, id="single_envelope")],
)
def test_dpa4_fp32_aoti_package_runs_on_target(
    monkeypatch,
    tmp_path,
    target_device,
    env_exp: int | None,
) -> None:
    """CPU tracing produces runnable CPU and CUDA packages for their target."""
    if target_device.type == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    try:
        import deepmd.pt.cxx_op  # noqa: F401
    except ImportError:
        if target_device.type == "cuda":
            pytest.skip("DeePMD-kit CUDA operators are unavailable")
    from torch._inductor import (
        aoti_compile_and_package,
        aoti_load_package,
    )

    from deepmd.pt.utils.compile_compat import (
        build_inductor_compile_options,
        patch_inductor_force_int64_indexing,
    )
    from deepmd.pt_expt.kernels import (
        edge_force_virial,
    )
    from deepmd.pt_expt.kernels.cuda.dpa4 import (
        edge_radial,
        grid_pair,
        wigner_dense,
        zonal_scatter,
    )

    cuda_modules = (
        edge_force_virial,
        edge_radial,
        grid_pair,
        wigner_dense,
        zonal_scatter,
    )
    if target_device.type == "cuda" and not all(
        module.op_available() for module in cuda_modules
    ):
        pytest.skip("The DPA4 CUDA operator set is incomplete")

    monkeypatch.setenv("DP_TRITON_INFER", "0")
    monkeypatch.setenv("DP_CUDA_INFER", "1")
    monkeypatch.setenv("DP_CUTILE_INFER", "0")
    monkeypatch.setenv("DP_CUTE_INFER", "0")
    monkeypatch.setattr(_env, "DEVICE", target_device)
    config = copy.deepcopy(_DPA4_CONFIG)
    config["descriptor"]["precision"] = "float32"
    config["descriptor"]["channels"] = 32
    config["descriptor"]["env_exp"] = env_exp
    config["fitting_net"]["precision"] = "float32"
    model = get_model(config).to("cpu").eval()
    data = {"model": model.serialize()}
    data["model"] = jitter_zero_arrays(data["model"], np.random.default_rng(104))

    lower = _trace_and_export(
        data,
        lower_kind="graph",
        do_atomic_virial=True,
    )
    targets = {str(node.target) for node in lower.program.graph_module.graph.nodes}
    if target_device.type == "cuda":
        assert all(any(op in target for target in targets) for op in CUDA_ONLY_OPS)
    else:
        assert all(not any(op in target for target in targets) for op in CUDA_ONLY_OPS)

    patch_inductor_force_int64_indexing()
    compile_options = build_inductor_compile_options(inference=True)
    compile_options["assert_indirect_indexing"] = False
    if target_device.type == "cuda":
        compile_options["realize_opcount_threshold"] = 0
    package_path = str(tmp_path / f"dpa4_fp32_{target_device.type}.pt2")
    aoti_compile_and_package(
        lower.program,
        package_path=package_path,
        inductor_configs=compile_options,
    )
    compiled = aoti_load_package(package_path)

    sample = build_synthetic_graph_inputs(
        model,
        e_max=None,
        nframes=1,
        nloc=8,
        dtype=torch.float64,
        device=target_device,
    )
    result = compiled(*sample)
    output = (
        dict(result.items())
        if hasattr(result, "items")
        else dict(zip(lower.metadata["output_keys"], result, strict=True))
    )
    assert output
    assert all(bool(torch.isfinite(value).all()) for value in output.values())
    assert torch.max(torch.abs(output["force"])).item() > 1e-6
    expected = lower.program.module()(*sample)
    for key, value in output.items():
        torch.testing.assert_close(value, expected[key], rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(
    os.environ.get("CI") == "true",
    reason="AOTInductor compile is slow (minutes); run locally only by default.",
)
@pytest.mark.parametrize(
    "lower_kind,expected_input_kind",
    [
        ("auto", "graph"),  # default now resolves to the graph lower
        ("nlist", "nlist"),  # dense kind stays reachable for back-compat
    ],
)
def test_dpa4_freeze_to_pt2(tmp_path, lower_kind, expected_input_kind) -> None:
    """End-to-end: DPA4 model freezes to a .pt2 archive with kind-conditional
    artifact layout (with-comm sidecar embedded for the ``"graph"`` kind's
    multi-rank exchange, single-artifact for the ``"nlist"`` kind's comm-less
    dense lower), and the regular artifact reproduces the matching eager
    forward (dense ``forward_common_lower`` for ``"nlist"``,
    ``forward_common_lower_graph`` for ``"graph"``).
    """
    model = get_model(_DPA4_CONFIG)
    model.to("cpu")
    model.eval()

    # 1. Serialize → deserialize_to_file (compiles and packs both artifacts).
    #
    # DPA4 deliberately zero-initializes several residual output
    # projections (see ``jitter_zero_arrays``'s docstring in
    # ``dpa4_fixtures.py``), so a fresh, untrained model is architecturally
    # edge-INDEPENDENT: force/virial are ~0 regardless of edge handling.
    # That would make the AOTI-vs-eager parity below vacuous (it couldn't
    # catch an inductor miscompile of the edge scatter/index_add path) for
    # either lower kind, so the jitter is applied uniformly to both
    # parametrizations.
    data = {"model": model.serialize()}
    data["model"] = jitter_zero_arrays(data["model"], np.random.default_rng(99))
    # Rebuild the eager reference model from the SAME jittered dict that
    # gets frozen below, so the AOTI artifact and the eager reference
    # compared against it are the same (edge-sensitive) model.
    model = BaseModel.deserialize(data["model"]).to("cpu")
    model.eval()
    pt2_path = str(tmp_path / f"test_dpa4_{expected_input_kind}.pt2")
    deserialize_to_file(pt2_path, data, lower_kind=lower_kind)
    assert os.path.exists(pt2_path)

    # 2. ZIP layout + metadata sanity. PyTorch's strict layout puts our
    #    sidecars under ``model/extra/`` (PT2_EXTRA_PREFIX).
    with zipfile.ZipFile(pt2_path, "r") as zf:
        names = set(zf.namelist())
        meta = json.loads(zf.read("model/extra/metadata.json").decode("utf-8"))
        if expected_input_kind == "graph":
            assert "model/extra/forward_lower_with_comm.pt2" in names, (
                "graph kind must embed the with-comm sidecar (multi-rank)"
            )
            assert meta["has_comm_artifact"] is True
        else:
            assert "model/extra/forward_lower_with_comm.pt2" not in names, (
                "nlist kind must stay single-artifact (dense lower is comm-less)"
            )
            assert meta["has_comm_artifact"] is False
    assert meta["type_map"] == _DPA4_CONFIG["type_map"]
    assert meta["rcut"] == model.get_rcut()
    # DPA4 is a message-passing GNN descriptor; only the graph lower
    # implements the cross-rank exchange (see module docstring).
    assert meta["has_message_passing"] is True
    assert meta["lower_input_kind"] == expected_input_kind

    # 3. The regular artifact loads.
    from torch._inductor import (
        aoti_load_package,
    )

    regular = aoti_load_package(pt2_path)

    if expected_input_kind == "nlist":
        # 4a. Dense-ABI eager reference vs. AOTI artifact parity on
        # forward_common_lower.
        # _make_sample_inputs creates tensors on _env.DEVICE (CUDA on a GPU
        # box); the eager reference model lives on CPU, so make explicit CPU
        # copies for it. The artifact call below gets separate _env.DEVICE
        # copies via _to_artifact_device.
        sample = _make_sample_inputs(model, nframes=1, has_spin=False)
        ext_coord, ext_atype, nlist_t, mapping_t, fparam, aparam, charge_spin = tuple(
            t if t is None else t.to("cpu") for t in sample
        )

        eager_out = model.forward_common_lower(
            ext_coord.detach().requires_grad_(True),
            ext_atype,
            nlist_t,
            mapping_t,
            fparam=fparam,
            aparam=aparam,
            do_atomic_virial=False,
            charge_spin=charge_spin,
        )

        # Anti-vacuity guard: fresh DPA4 is edge-independent (forces ~0);
        # confirm the jitter above made the eager reference force
        # non-trivial, else the AOTI parity below would pass trivially.
        f_ref = eager_out["energy_derv_r"].detach().cpu().numpy()
        assert np.abs(f_ref).max() > 1e-6, (
            f"eager reference force is near-zero ({np.abs(f_ref).max():.3e}); "
            f"jitter not effective -- AOTI parity check would be vacuous"
        )

        # The artifact is compiled for _env.DEVICE (move_to_device_pass in
        # deserialize_to_file); move inputs there while the eager reference
        # above stays on CPU.
        (
            d_ext_coord,
            d_ext_atype,
            d_nlist_t,
            d_mapping_t,
            d_fparam,
            d_aparam,
            d_charge_spin,
        ) = _to_artifact_device(
            ext_coord, ext_atype, nlist_t, mapping_t, fparam, aparam, charge_spin
        )
        artifact_out = regular(
            d_ext_coord,
            d_ext_atype,
            d_nlist_t,
            d_mapping_t,
            d_fparam,
            d_aparam,
            d_charge_spin,
        )

        # The AOTI artifact returns the internal forward_common_lower keys;
        # compare every key it produces against the eager reference (fp64
        # AOTI tolerance).
        compared = 0
        for key, val in artifact_out.items():
            if key not in eager_out or eager_out[key] is None or val is None:
                continue
            np.testing.assert_allclose(
                val.detach().cpu().numpy(),
                eager_out[key].detach().cpu().numpy(),
                rtol=1e-10,
                atol=1e-10,
                err_msg=f"artifact vs eager forward_common_lower differs: {key}",
            )
            compared += 1
        # Guard against a vacuous pass (no overlapping keys compared).
        assert compared > 0, (
            f"no overlapping output keys compared; artifact keys="
            f"{sorted(artifact_out)}, eager keys={sorted(eager_out)}"
        )
        # The energy output must be among the compared keys.
        assert "energy_redu" in artifact_out or "energy" in artifact_out
    else:
        # 4b. NeighborGraph-ABI eager reference vs. AOTI artifact parity on
        # forward_common_lower_graph. Metadata carries the edge dtype the
        # graph artifact was frozen with.
        assert meta["graph_edge_dtype"] in ("float32", "float64")

        sample = build_synthetic_graph_inputs(
            model,
            e_max=None,
            nframes=1,
            nloc=6,
            dtype=torch.float64,
            device=torch.device("cpu"),
        )
        atype, n_node, n_local, ei, ev, em, do, drp, so, srp, fp, ap, cs = sample

        eager_internal = model.forward_common_lower_graph(
            atype,
            n_node,
            n_local,
            ei,
            ev,
            em,
            do,
            drp,
            so,
            srp,
            destination_sorted=True,
            fparam=fp,
            aparam=ap,
            do_atomic_virial=True,
            charge_spin=cs,
        )
        # The graph AOTI artifact was frozen via forward_lower_graph_exportable,
        # which translates the internal fitting keys ("energy_redu",
        # "energy_derv_r", ...) to the public forward_lower convention
        # ("energy", "force", ...) -- see ener_model.py:441. Apply the same
        # translation to the eager reference so the two key sets line up.
        eager_out = _translate_energy_keys(
            eager_internal,
            do_grad_r=model.do_grad_r("energy"),
            do_grad_c=model.do_grad_c("energy"),
            do_atomic_virial=True,
            local=True,
        )

        # Anti-vacuity guard: fresh DPA4 is edge-independent (forces ~0);
        # confirm the jitter above made the eager reference force
        # non-trivial, else the AOTI parity below would pass trivially.
        f_ref = eager_out["force"].detach().cpu().numpy()
        assert np.abs(f_ref).max() > 1e-6, (
            f"eager reference force is near-zero ({np.abs(f_ref).max():.3e}); "
            f"jitter not effective -- AOTI parity check would be vacuous"
        )

        # The artifact is compiled for _env.DEVICE (move_to_device_pass in
        # deserialize_to_file); move inputs there while the eager reference
        # above stays on CPU.
        (
            d_atype,
            d_n_node,
            d_n_local,
            d_ei,
            d_ev,
            d_em,
            d_do,
            d_drp,
            d_so,
            d_srp,
            d_fp,
            d_ap,
            d_cs,
        ) = _to_artifact_device(
            atype, n_node, n_local, ei, ev, em, do, drp, so, srp, fp, ap, cs
        )
        artifact_out = regular(
            d_atype,
            d_n_node,
            d_n_local,
            d_ei,
            d_ev,
            d_em,
            d_do,
            d_drp,
            d_so,
            d_srp,
            d_fp,
            d_ap,
            d_cs,
        )

        # Compare every key the artifact produces against the (translated)
        # eager reference.
        compared = 0
        for key, val in artifact_out.items():
            if key not in eager_out or eager_out[key] is None or val is None:
                continue
            np.testing.assert_allclose(
                val.detach().cpu().numpy(),
                eager_out[key].detach().cpu().numpy(),
                rtol=1e-10,
                atol=1e-10,
                err_msg=(
                    f"artifact vs eager forward_common_lower_graph differs: {key}"
                ),
            )
            compared += 1
        assert compared > 0, (
            f"no overlapping output keys compared; artifact keys="
            f"{sorted(artifact_out)}, eager keys={sorted(eager_out)}"
        )
        assert "energy_redu" in artifact_out or "energy" in artifact_out


# =============================================================================
# Task 6: graph-kind ``.pt2`` freeze for the NATIVE-spin DPA4 wrapper
# (``NativeSpinEnergyModel``, type ``native_spin``) -- spin rides the
# NeighborGraph lower ONLY (no dense/nlist lower; the graph lower carries the
# same with-comm feature-exchange sidecar as spin-free DPA4). The VIRTUAL-atom
# spin scheme (``SpinModel``, type ``spin_ener``) has no graph-lower
# implementation at all and must keep raising ``NotImplementedError``.
# =============================================================================

# Minimal virtual-atom (deepspin) spin config: a non-GNN se_e2_a backbone is
# enough to prove the graph-form rejection still fires for "spin_ener" --
# the rejection happens before any tracing/AOTI compile, so this stays fast.
_VIRTUAL_SPIN_CONFIG = {
    "type_map": ["O", "H"],
    "descriptor": {
        "type": "se_e2_a",
        "sel": [4, 4],
        "rcut_smth": 0.5,
        "rcut": 4.0,
        "neuron": [4, 4],
        "resnet_dt": False,
        "axis_neuron": 2,
        "precision": "float64",
        "type_one_side": True,
        "seed": 1,
    },
    "fitting_net": {
        "neuron": [4, 4],
        "resnet_dt": True,
        "precision": "float64",
        "seed": 1,
    },
    "spin": {
        "use_spin": [True, False],
        "virtual_scale": [0.3140],
    },
}


def _freeze_native_spin(model_file) -> None:
    """Freeze a jittered native-spin DPA4 model to a graph-kind ``.pt2``.

    Mirrors ``test_dpa4_freeze_to_pt2``'s serialize -> ``deserialize_to_file``
    sequence, but native spin has ONLY a graph lower (no dense/nlist lower --
    see ``NativeSpinEnergyModel``'s module docstring), so ``lower_kind="graph"``
    is explicit rather than parametrized. ``_build_native_spin_model_cpu``
    already jitters DPA4's zero-initialized residual projections (else the
    model is architecturally spin-independent -- see that helper's
    docstring), so no extra jitter step is needed here.
    """
    model = _build_native_spin_model_cpu()
    data = {"model": model.serialize()}
    deserialize_to_file(str(model_file), data, lower_kind="graph")


@pytest.mark.skipif(
    os.environ.get("CI") == "true",
    reason="AOTInductor compile is slow (minutes); run locally only by default.",
)
def test_native_spin_graph_freeze(tmp_path) -> None:
    """Native-spin DPA4 freezes to a single graph-kind .pt2 artifact."""
    model_file = tmp_path / "dpa4_spin_graph.pt2"
    _freeze_native_spin(model_file)

    with zipfile.ZipFile(model_file) as z:
        names = z.namelist()
        # AOTInductor also embeds its OWN internal per-kernel files whose
        # names end with "metadata.json" (e.g.
        # "<hash>.wrapper_metadata.json", "<hash>.kernel_metadata.json"
        # under "data/aotinductor/model/") -- read the exact PyTorch
        # PT2_EXTRA_PREFIX path for OUR sidecar, not a fragile
        # ``endswith("metadata.json")`` scan (mirrors
        # ``test_dpa4_freeze_to_pt2`` above).
        md = json.loads(z.read("model/extra/metadata.json").decode("utf-8"))

    assert md["type_map"] == NATIVE_SPIN_CONFIG["type_map"]
    assert md["lower_input_kind"] == "graph"
    assert md["is_spin"] is True
    # The spin input is per-node with ghost rows delivered by the LAMMPS
    # ``sp`` forward-comm, so only the per-block ghost FEATURE refresh crosses
    # ranks. The graph lower of a native-spin model takes the border plan as
    # inputs and runs that exchange in its main program, so no with-comm
    # artifact is embedded.
    assert md["has_comm_artifact"] is False
    assert md["has_message_passing"] is True
    assert md["ntypes_spin"] == 1  # use_spin=[True, False]
    assert md["use_spin"] == [True, False]
    assert "force_mag" in md["output_keys"]
    for key in ("atom_energy", "energy", "force", "virial"):
        assert key in md["output_keys"]
    assert not any(n.endswith("forward_lower_with_comm.pt2") for n in names)


def test_native_spin_nlist_deserialize_rejected(tmp_path) -> None:
    """``deserialize_to_file`` fails fast on ``native_spin`` + non-graph lower.

    Native spin has no dense/nlist lower; without this guard the default
    ``lower_kind="nlist"`` used to fail deep inside tracing with an opaque
    ``TypeError``. The guard raises before any tracing/compile, so this
    stays fast.
    """
    model = _build_native_spin_model_cpu()
    data = {"model": model.serialize()}
    with pytest.raises(
        ValueError,
        match="only the NeighborGraph and compact canonical lowers",
    ):
        deserialize_to_file(str(tmp_path / "spin_nlist.pte"), data, lower_kind="nlist")


@pytest.mark.skipif(
    os.environ.get("CI") == "true",
    reason="AOTInductor compile is slow (minutes); run locally only by default.",
)
def test_native_spin_default_freeze_routes_to_graph(tmp_path) -> None:
    """Public ``freeze()`` default path yields a graph-kind ``.pt2``.

    Freezes a native-spin checkpoint WITHOUT supplying ``lower_kind`` (and
    with a suffixless output, as the CLI passes it): the public freeze layer
    must resolve native spin to the graph lower BEFORE choosing the export
    ABI and the default output suffix.
    """
    import copy

    from deepmd.pt_expt.entrypoints.main import (
        freeze,
    )
    from deepmd.pt_expt.train.wrapper import (
        ModelWrapper,
    )

    model = _build_native_spin_model_cpu()
    wrapper = ModelWrapper(model, model_params=copy.deepcopy(NATIVE_SPIN_CONFIG))
    ckpt = tmp_path / "model.pt"
    torch.save({"model": wrapper.state_dict()}, ckpt)

    output = tmp_path / "frozen_native_spin"  # suffixless: default CLI form
    freeze(model=str(ckpt), output=str(output))

    pt2 = output.with_suffix(".pt2")
    assert pt2.exists(), "default suffix must follow the resolved graph kind"
    with zipfile.ZipFile(pt2) as z:
        md = json.loads(z.read("model/extra/metadata.json").decode("utf-8"))
    assert md["lower_input_kind"] == "graph"
    assert md["is_spin"] is True


@pytest.mark.parametrize("requested", ["nlist", None])
def test_lower_kind_override_warns_only_when_requested(
    tmp_path, caplog, requested
) -> None:
    """Overriding the caller's lower_kind must be WARNED, not silent.

    The dense lower is deprecated here, so a graph-capable model is forced
    onto the graph lower even when the caller asked for "nlist". The two
    lowers are not numerically identical, so the override has to be visible
    in the log rather than inferred from the output suffix. The default
    (``requested=None``) resolves to the graph lower without a warning, since
    the caller asked for nothing to override.

    The export itself is stubbed: this pins the resolution and its log, which
    a real compile would not test further.
    """
    import copy
    import logging
    from unittest import (
        mock,
    )

    from deepmd.pt_expt.entrypoints.main import (
        freeze,
    )
    from deepmd.pt_expt.model.get_model import (
        get_model,
    )
    from deepmd.pt_expt.train.wrapper import (
        ModelWrapper,
    )

    config = copy.deepcopy(_DPA4_CONFIG)
    model = get_model(copy.deepcopy(config)).to(torch.device("cpu")).eval()
    wrapper = ModelWrapper(model, model_params=copy.deepcopy(config))
    ckpt = tmp_path / "model.pt"
    torch.save({"model": wrapper.state_dict()}, ckpt)

    seen: dict = {}

    def _stub(model_file, data, *args, **kwargs):
        seen["model_file"] = model_file
        seen["lower_kind"] = kwargs.get("lower_kind")

    with (
        # ``freeze`` imports it inside the function, so patch it at source
        mock.patch("deepmd.pt_expt.utils.serialization.deserialize_to_file", _stub),
        caplog.at_level(logging.WARNING, logger="deepmd.pt_expt.entrypoints.main"),
    ):
        freeze(
            model=str(ckpt),
            output=str(tmp_path / "frozen"),
            **({} if requested is None else {"lower_kind": requested}),
        )

    warned = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    overridden = any("OVERRIDDEN" in m for m in warned)
    assert overridden == (requested is not None), (
        f"requested lower_kind={requested!r}: override warnings {warned}"
    )
    # ... and it really did override, both in the export call, which selects
    # the schema of the graph lower, and the suffix
    assert seen["lower_kind"] == "auto"
    assert seen["model_file"].endswith(".pt2")


def test_bridged_default_freeze_routes_to_graph(tmp_path) -> None:
    """A ZBL-bridged model also default-freezes to a graph-kind ``.pt2``.

    The dense lower is deprecated in this backend, and for a bridged model
    it does not exist at all: the analytical term's ``forward_atomic``
    raises on the dense route. The default ``lower_kind="auto"`` therefore
    resolves through the graph-lower capability of the model, which a
    bridged composition answers like a native-spin model does.
    """
    import copy
    from unittest import (
        mock,
    )

    from deepmd.pt_expt.entrypoints.main import (
        freeze,
    )
    from deepmd.pt_expt.model.get_model import (
        get_model,
    )
    from deepmd.pt_expt.train.wrapper import (
        ModelWrapper,
    )

    config = copy.deepcopy(_DPA4_CONFIG)
    config["bridging_method"] = "ZBL"
    model = get_model(copy.deepcopy(config)).to(torch.device("cpu")).eval()
    wrapper = ModelWrapper(model, model_params=copy.deepcopy(config))
    ckpt = tmp_path / "model.pt"
    torch.save({"model": wrapper.state_dict()}, ckpt)

    output = tmp_path / "frozen_bridged"  # suffixless: default CLI form
    # This test pins the public entry point's route and default suffix. The
    # bridged with-comm export test exercises real tracing and AOTI packaging.
    with mock.patch("deepmd.pt_expt.utils.serialization.deserialize_to_file") as export:
        freeze(model=str(ckpt), output=str(output))

    export.assert_called_once()
    args, kwargs = export.call_args
    assert args[0] == str(output.with_suffix(".pt2")), (
        "default suffix must follow the resolved graph kind"
    )
    # The export selects the schema of the graph lower.
    assert kwargs["lower_kind"] == "auto"


def test_virtual_spin_graph_freeze_still_rejected(tmp_path) -> None:
    """spin_ener (virtual) graph freeze keeps raising ``NotImplementedError``.

    The virtual-atom scheme doubles the atom count (real + virtual) and has
    no graph-lower implementation; only the native scheme
    (``native_spin``) is graph-eligible (see the module docstring
    above).
    """
    model = get_model(_VIRTUAL_SPIN_CONFIG)
    model.to("cpu")
    model.eval()
    data = {"model": model.serialize()}
    assert data["model"]["type"] == "spin_ener"

    with pytest.raises(NotImplementedError, match="graph-form"):
        deserialize_to_file(
            str(tmp_path / "virtual_spin_graph.pt2"), data, lower_kind="graph"
        )


# =============================================================================
# Task 7: DeepEval graph fast path for the NATIVE-spin ``.pt2`` -- the frozen
# artifact from Task 6 above must be evaluable through the public DeepPot API
# (``deepmd.pt_expt.infer.deep_eval.DeepEval._eval_model_graph_spin``), NOT
# just constructible.  Compares against the EAGER pt_expt
# ``NativeSpinEnergyModel.forward`` on the SAME weights/system (rtol=atol=1e-10,
# CPU fp64 -- project convention for same-math weight-copied parity).
# =============================================================================

_SPIN_EVAL_NATOMS = 6
_SPIN_EVAL_ATYPES = np.array([0, 0, 0, 1, 1, 1], dtype=np.int32)  # Ni,Ni,Ni,O,O,O
_SPIN_EVAL_COORDS = np.array(
    [
        [1.0, 1.0, 1.0],
        [3.2, 1.4, 1.1],
        [1.3, 1.8, 1.0],
        [0.4, 1.2, 1.6],
        [3.6, 2.0, 1.3],
        [3.4, 0.7, 1.7],
    ],
    dtype=np.float64,
).reshape(1, _SPIN_EVAL_NATOMS, 3)
_SPIN_EVAL_CELL = (np.eye(3, dtype=np.float64) * 6.0).reshape(1, 9)
# Deliberately NOT pre-masked by type (mirrors TestNativeSpinEnergyModelPtExpt):
# the model's own descriptor gating must zero the non-spin (type 1) rows.
_SPIN_EVAL_SPINS = np.array(
    [
        [0.11, 0.05, -0.02],
        [-0.07, 0.09, 0.03],
        [0.02, -0.06, 0.08],
        [0.01, -0.01, 0.02],
        [-0.02, 0.03, -0.01],
        [0.015, 0.02, -0.03],
    ],
    dtype=np.float64,
).reshape(1, _SPIN_EVAL_NATOMS, 3)


@pytest.mark.skipif(
    os.environ.get("CI") == "true" and os.environ.get("DP_TEST_SPIN_EXPORT") != "1",
    reason="Set DP_TEST_SPIN_EXPORT=1 to run the native-spin AOTInductor check in CI.",
)
def test_deep_eval_graph_spin_parity(tmp_path) -> None:
    """DeepEval on a graph-kind native-spin ``.pt2`` matches eager ``forward``.

    Exercises ``DeepEval._eval_model_spin``'s ``lower_input_kind == "graph"``
    branch end to end through the public ``DeepPot`` API: energy, force,
    force_mag and (global) virial must reproduce the eager
    ``NativeSpinEnergyModel.forward`` on the identical weights and system.
    ``mask_mag`` is not exported by the graph ABI; the DeepEval adapter
    synthesizes it from the artifact's ``use_spin`` metadata and the input
    atom types (see ``_eval_model_graph_spin``), and this test asserts the
    exact boolean mask through the public DeepPot API.
    """
    from deepmd.infer import (
        DeepPot,
    )

    model = _build_native_spin_model_cpu()

    coord_t = torch.tensor(_SPIN_EVAL_COORDS, dtype=torch.float64)
    atype_t = torch.tensor(
        _SPIN_EVAL_ATYPES.reshape(1, _SPIN_EVAL_NATOMS), dtype=torch.int64
    )
    spin_t = torch.tensor(_SPIN_EVAL_SPINS, dtype=torch.float64)
    box_t = torch.tensor(_SPIN_EVAL_CELL, dtype=torch.float64)
    ref = model.forward(coord_t, atype_t, spin_t, box=box_t)

    # Anti-vacuity: a bare (non-jittered) DPA4 zero-initializes residual
    # projections, which would make force_mag identically zero and the
    # parity check below vacuous by construction (see
    # ``_build_native_spin_model_cpu``'s docstring for why jitter fixes
    # this).
    fm_max = ref["force_mag"].abs().max().item()
    assert fm_max > 1e-6, (
        "expected the jittered model's force_mag to be non-trivial; got "
        f"max |force_mag| = {fm_max:.3e} (jitter not effective -- the "
        "parity check below would be vacuous)"
    )

    model_file = tmp_path / "dpa4_spin_graph_eval.pt2"
    data = {"model": model.serialize()}
    deserialize_to_file(str(model_file), data, lower_kind="graph")

    dp = DeepPot(str(model_file), auto_batch_size=False)
    assert dp.has_spin
    e, f, v, fm, mm = dp.eval(
        _SPIN_EVAL_COORDS,
        _SPIN_EVAL_CELL,
        _SPIN_EVAL_ATYPES,
        atomic=False,
        spin=_SPIN_EVAL_SPINS,
    )

    # Public DeepPot contract: mask_mag marks spin-active atoms
    # (use_spin=[True, False] x atypes [0,0,0,1,1,1]).
    np.testing.assert_array_equal(
        mm.reshape(-1).astype(bool),
        np.array([True, True, True, False, False, False]),
        err_msg="mask_mag",
    )
    np.testing.assert_allclose(
        e.reshape(-1),
        ref["energy"].detach().numpy().reshape(-1),
        rtol=1e-10,
        atol=1e-10,
        err_msg="energy",
    )
    np.testing.assert_allclose(
        f.reshape(-1),
        ref["force"].detach().numpy().reshape(-1),
        rtol=1e-10,
        atol=1e-10,
        err_msg="force",
    )
    np.testing.assert_allclose(
        fm.reshape(-1),
        ref["force_mag"].detach().numpy().reshape(-1),
        rtol=1e-10,
        atol=1e-10,
        err_msg="force_mag",
    )
    np.testing.assert_allclose(
        v.reshape(-1),
        ref["virial"].detach().numpy().reshape(-1),
        rtol=1e-10,
        atol=1e-10,
        err_msg="virial",
    )

    # Distinct geometries and spins expose cross-frame indexing errors.
    coords = np.concatenate([_SPIN_EVAL_COORDS, _SPIN_EVAL_COORDS * 1.06])
    cells = np.concatenate([_SPIN_EVAL_CELL, _SPIN_EVAL_CELL * 1.06])
    spins = np.concatenate([_SPIN_EVAL_SPINS, _SPIN_EVAL_SPINS * 0.8])
    counts = []
    for i in range(2):
        graph, _, _, _ = dp.deep_eval._build_device_graph(
            coords[i : i + 1], cells[i : i + 1], _SPIN_EVAL_ATYPES, canonical=False
        )
        counts.append(int(graph.edge_mask.sum()))
    assert counts[0] != counts[1]
    batch = dp.eval(coords, cells, _SPIN_EVAL_ATYPES, spin=spins)
    second = dp.eval(coords[1:], cells[1:], _SPIN_EVAL_ATYPES, spin=spins[1:])
    for actual, first_frame, second_frame in zip(
        batch, (e, f, v, fm, mm), second, strict=True
    ):
        expected = np.concatenate([first_frame, second_frame])
        assert np.isfinite(actual).all()
        np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-10)


@pytest.mark.skipif(
    os.environ.get("CI") == "true",
    reason="AOTInductor compile is slow (minutes); run locally only by default.",
)
def test_native_spin_chg_spin_graph_freeze(tmp_path) -> None:
    """COMBINED native-spin + charge-spin FiLM freezes to a graph .pt2.

    Review 3638047227: the combined public configuration must export. The
    charge_spin slot rides the ABI tail (slot 13); metadata carries the
    chg-spin fields the C++/DeepEval loaders key on.
    """
    import copy

    from deepmd.pt_expt.descriptor.dpa4 import (
        DescrptDPA4,
    )
    from deepmd.pt_expt.model.get_model import get_model as pt_expt_get_model

    from ...dpa4_fixtures import (
        jitter_zero_arrays,
    )
    from .test_dpa4_native_spin import (
        COMBINED_CHG_SPIN_CONFIG,
    )

    cpu = torch.device("cpu")
    model = pt_expt_get_model(copy.deepcopy(COMBINED_CHG_SPIN_CONFIG))
    ds = model.atomic_model.descriptor
    jittered = jitter_zero_arrays(ds.serialize(), np.random.default_rng(21))
    model.atomic_model.descriptor = DescrptDPA4.deserialize(jittered).to(cpu)
    model = model.to(cpu).eval()
    data = {"model": model.serialize()}
    model_file = tmp_path / "dpa4_spin_chg_graph.pt2"
    deserialize_to_file(str(model_file), data, lower_kind="graph")

    with zipfile.ZipFile(model_file) as z:
        md = json.loads(z.read("model/extra/metadata.json").decode("utf-8"))
    assert md["is_spin"] is True
    assert md["lower_input_kind"] == "graph"
    assert md["has_chg_spin_ebd"] is True
    assert md["dim_chg_spin"] == 2
    assert "force_mag" in md["output_keys"]

    # DeepEval through the compiled artifact: the slot-13 charge_spin is
    # LIVE (an integer-valued change moves the energy) and matches the eager
    # forward with the same conditioning at the cross-artifact tolerance.
    from deepmd.infer import (
        DeepPot,
    )

    dp = DeepPot(str(model_file))
    assert dp.has_spin
    cs1 = np.array([[1.0, 2.0]])
    e1, f1, _v1, fm1, _mm1 = dp.eval(
        _SPIN_EVAL_COORDS,
        _SPIN_EVAL_CELL,
        _SPIN_EVAL_ATYPES,
        atomic=False,
        spin=_SPIN_EVAL_SPINS,
        charge_spin=cs1,
    )
    e0, _f0, _v0, _fm0, _mm0 = dp.eval(
        _SPIN_EVAL_COORDS,
        _SPIN_EVAL_CELL,
        _SPIN_EVAL_ATYPES,
        atomic=False,
        spin=_SPIN_EVAL_SPINS,
        charge_spin=np.array([[0.0, 0.0]]),
    )
    de = float(np.abs(np.asarray(e1) - np.asarray(e0)).max())
    assert de > 1e-10, f"charge_spin slot dead through the artifact: {de:.3e}"

    coord_t = torch.tensor(_SPIN_EVAL_COORDS, dtype=torch.float64).reshape(1, -1, 3)
    atype_t = torch.tensor(_SPIN_EVAL_ATYPES, dtype=torch.int64).reshape(1, -1)
    box_t = torch.tensor(_SPIN_EVAL_CELL, dtype=torch.float64).reshape(1, 9)
    spin_t = torch.tensor(_SPIN_EVAL_SPINS, dtype=torch.float64).reshape(1, -1, 3)
    ref = model.forward(
        coord_t,
        atype_t,
        spin_t,
        box=box_t,
        charge_spin=torch.tensor(cs1, dtype=torch.float64),
    )
    np.testing.assert_allclose(
        np.asarray(e1).reshape(-1),
        ref["energy"].detach().numpy().reshape(-1),
        rtol=1e-10,
        atol=1e-10,
        err_msg="combined energy vs eager",
    )
    np.testing.assert_allclose(
        np.asarray(fm1).reshape(-1),
        ref["force_mag"].detach().numpy().reshape(-1),
        rtol=1e-10,
        atol=1e-10,
        err_msg="combined force_mag vs eager",
    )
