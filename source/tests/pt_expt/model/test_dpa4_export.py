# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4 freeze, deployment metadata and parity with eager evaluation.

DPA4 exports retain every neighbor within the cutoff. The double-precision
model exchanges ghost features through a separate communication program.
Native-spin models take the halo plan directly in the graph program.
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
from unittest import (
    mock,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.output_def import (
    translate_output,
)
from deepmd.pt_expt.export.serialization import (
    deserialize_to_file,
)
from deepmd.pt_expt.model.get_model import (
    get_model,
)
from deepmd.pt_expt.model.model import (
    BaseModel,
)
from deepmd.pt_expt.runtime import env as _env

from ...dpa4_fixtures import (
    dpa4_model_config,
    four_atom_spin_inputs,
    jitter_zero_arrays,
)
from ..export_helpers import (
    graph_example,
    trace_model,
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
    """Move tensors to the compile target while the eager model stays on CPU."""
    return tuple(t if t is None else t.to(_env.DEVICE) for t in tensors)


_DPA4_CONFIG = dpa4_model_config()


# DPA4 operators that exist only as CUDA kernels, so a CPU graph must not
# select any of them and a CUDA graph must select all of them.
#
# ``edge_force_virial`` is deliberately absent: it ships a CPU kernel
# (``source/op/pt/graph/edge_force_virial_cpu.cc``) alongside the CUDA one, so a
# CPU graph selecting it is the intended behaviour rather than a leak.
CUDA_ONLY_OPS = (
    "dpa4_edge_radial",
    "dpa4_wigner_dense",
    "dpa4_grid_pair",
    "dpa4_zonal_scatter",
)


@pytest.mark.cpu_ci
@pytest.mark.parametrize(("native", "bridging"), [(False, "none"), (True, "zbl")])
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
    from deepmd.pt_expt.model.state import (
        ModelState,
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
    wrapper = ModelState(model, model_params=copy.deepcopy(config))
    checkpoint = tmp_path / "o3.pt"
    output = tmp_path / "o3.pte"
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


@pytest.mark.cpu_ci
def test_block_cutoff_freeze_roundtrip(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A compiled graph shrinks and expands its compact edge axis between blocks."""
    from deepmd.infer import (
        DeepPot,
    )
    from deepmd.pt_expt.entrypoints.main import (
        freeze,
    )
    from deepmd.pt_expt.model.state import (
        ModelState,
    )

    monkeypatch.setattr(_env, "DEVICE", torch.device("cpu"))
    # The first geometry gives 10, 6 and 8 directed edges, the last gives none.
    cutoffs = [4.0, 2.5, 3.5]
    config = copy.deepcopy(_DPA4_CONFIG)
    config["descriptor"].update(
        rcut=cutoffs,
        l_schedule=[1, 1, 2],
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
    wrapper = ModelState(model, model_params=copy.deepcopy(config))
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


@pytest.mark.cpu_ci
def test_graph_export_sort_compaction_large_axis(tmp_path: Path) -> None:
    """Sort profitability cannot cap a subsequent compact graph axis at int16."""
    from deepmd.pt_expt.execution.compat import (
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


# The single-frame sample keeps both N and the CSR length N + 1 distinct
# from the radial width (8) and cell width (9). The first valid N is 10.
@pytest.mark.parametrize(("with_comm", "atoms_per_frame"), [(False, 127), (True, 10)])
def test_dpa4_cuda_aoti_trace_sample(
    monkeypatch: pytest.MonkeyPatch, with_comm: bool, atoms_per_frame: int
) -> None:
    """Only the main graph uses the CUDA freeze profile for sampling."""
    config = copy.deepcopy(_DPA4_CONFIG)
    config["descriptor"].update(kmax=0, precision="float32")
    config["fitting_net"]["precision"] = "float32"
    monkeypatch.setattr(_env, "DEVICE", torch.device("cpu"))
    # The trace is intercepted before any border operator is used.
    monkeypatch.setattr(
        "deepmd.pt_expt.execution.communication.ensure_comm_registered", lambda: None
    )
    from deepmd.pt_expt.export.inputs import (
        trace_inputs,
    )
    from deepmd.pt_expt.export.snapshot import (
        prepare_model,
        resolve_export,
    )

    snapshot = resolve_export(
        "model.pt2",
        {"model": get_model(config).serialize()},
        "graph",
        device=torch.device("cuda"),
    )
    with snapshot.kernel_policy():
        prepared = prepare_model(snapshot, do_atomic_virial=True, with_comm=with_comm)
        inputs = trace_inputs(prepared, with_comm=with_comm)
    sample = inputs.named()
    counts = sample["n_node"]
    assert sample["atype"].numel() == counts.numel() * atoms_per_frame
    assert (counts == atoms_per_frame).all()
    assert bool(inputs.exchange_names) is with_comm
    if with_comm:
        assert counts.numel() == 1


@pytest.mark.parametrize(
    ("device", "env_exp"), [("cpu", None), ("cuda", None), ("cuda", 5)]
)
def test_dpa4_fp32_export_matches_eager(
    monkeypatch: pytest.MonkeyPatch, device: str, env_exp: int | None
) -> None:
    """Select operators for the target and replay dynamic graphs against eager CPU."""
    from deepmd.pt_expt.kernels.utils import (
        kernel_target,
        operator_available,
    )

    monkeypatch.setattr(_env, "DEVICE", torch.device(device))
    required_ops = (*CUDA_ONLY_OPS, "edge_force_virial")
    if device == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("CUDA is required")
        if not all(operator_available(op) for op in required_ops):
            pytest.skip("The DPA4 CUDA operator set is incomplete")

    monkeypatch.setenv("DP_TRITON_INFER", "2" if device == "cpu" else "0")
    monkeypatch.setenv("DP_CUDA_INFER", "1")
    monkeypatch.setenv("DP_CUTILE_INFER", "0")
    monkeypatch.setenv("DP_CUTE_INFER", "0")
    cpu = torch.device("cpu")
    config = copy.deepcopy(_DPA4_CONFIG)
    config["descriptor"].update(precision="float32", channels=32, env_exp=env_exp)
    config["fitting_net"]["precision"] = "float32"
    # Nonzero residual projections make forces sensitive to the edge set.
    with kernel_target(cpu):
        record = jitter_zero_arrays(
            get_model(config).serialize(), np.random.default_rng(103)
        )
        model = BaseModel.deserialize(record).to(cpu).eval()

    lower = trace_model(
        {"model": record},
        lower_kind="graph",
        aoti=True,
        do_atomic_virial=True,
    )
    targets = {str(node.target) for node in lower.program.graph.nodes}
    if device == "cuda":
        assert {f"deepmd.{op}.default" for op in required_ops} <= targets
    else:
        assert not any(op in name for op in CUDA_ONLY_OPS for name in targets)

    exported = lower.program.module()
    for nloc in (6, 8):
        sample = graph_example(
            model, nframes=1, nloc=nloc, dtype=torch.float64, device=cpu
        )
        with kernel_target(cpu):
            eager = model.forward_common_lower_graph(
                **sample.named(), destination_sorted=True, do_atomic_virial=True
            )
        reference = translate_output(
            model.model_output_def(), eager, model.output_kind, do_atomic_virial=True
        )
        assert reference["force"].abs().max() > 1e-6
        output = exported(*_to_artifact_device(*sample.args))
        assert all(value.device.type == device for value in output.values())
        actual = {key: value.cpu() for key, value in output.items()}
        assert all(torch.isfinite(value).all() for value in actual.values())
        torch.testing.assert_close(actual, reference, rtol=1e-4, atol=1e-5)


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
    lower = trace_model(
        data,
        lower_kind="graph",
        aoti=True,
        do_atomic_virial=True,
    )
    targets = {str(node.target) for node in lower.program.graph_module.graph.nodes}
    assert any("sezm_triton.edge_force_assembly" in target for target in targets)

    sample = graph_example(
        model,
        nframes=1,
        nloc=6,
        dtype=torch.float64,
        device=torch.device("cuda"),
    )
    output = lower.program.module()(*sample.args)
    assert all(
        value is None or bool(torch.isfinite(value).all()) for value in output.values()
    )
    assert torch.max(torch.abs(output["force"])).item() > 1e-6


@pytest.mark.skipif(
    os.environ.get("CI") == "true",
    reason="AOTInductor compile is slow (minutes); run locally only by default.",
)
def test_dpa4_freeze_to_pt2(tmp_path: Path) -> None:
    """Default export preserves the full graph and its communication program."""
    from torch._inductor import (
        aoti_load_package,
    )

    # Nonzero residual projections make the output sensitive to the edge set.
    record = jitter_zero_arrays(
        get_model(_DPA4_CONFIG).serialize(), np.random.default_rng(99)
    )
    model = BaseModel.deserialize(record).to("cpu").eval()
    record["descriptor"]["config"]["sel"] = [1]
    pt2_path = str(tmp_path / "dpa4.pt2")
    deserialize_to_file(pt2_path, {"model": record})

    with zipfile.ZipFile(pt2_path) as archive:
        assert "model/data/deepmd/forward_lower_with_comm.pt2" in archive.namelist()
        meta = json.loads(archive.read("model/extra/metadata.json"))
    assert meta["has_comm_artifact"] is True
    assert meta["has_message_passing"] is True
    assert meta["type_map"] == _DPA4_CONFIG["type_map"]
    assert meta["rcut"] == model.get_rcut()
    assert meta["sel"] == [1]
    assert meta["full_neighbor_list"] is True
    assert meta["lower_input_kind"] == "graph"
    assert meta["graph_edge_dtype"] == "float64"

    sample = graph_example(
        model,
        nframes=1,
        nloc=6,
        dtype=torch.float64,
        device=torch.device("cpu"),
    )
    inputs = sample.named()
    assert inputs["edge_mask"].sum() > inputs["atype"].numel() * sum(meta["sel"])
    eager_internal = model.forward_common_lower_graph(
        **inputs, destination_sorted=True, do_atomic_virial=True
    )
    eager_out = translate_output(
        model.model_output_def(),
        eager_internal,
        model.output_kind,
        do_atomic_virial=True,
    )
    regular = aoti_load_package(pt2_path)
    artifact_out = regular(*_to_artifact_device(*sample.args))
    for key in ("energy", "force", "virial"):
        assert eager_out[key].abs().max() > 1e-6
    required = {"energy", "force", "virial", "atom_energy", "atom_virial"}
    assert required <= artifact_out.keys()
    for key, value in artifact_out.items():
        torch.testing.assert_close(
            value.cpu(), eager_out[key], rtol=1e-10, atol=1e-10, msg=key
        )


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


@pytest.mark.parametrize("native", [False, True])
def test_dpa4_nlist_deserialize_rejected(tmp_path: Path, native: bool) -> None:
    """A dense lower would truncate the neighborhood of either model."""
    model = _build_native_spin_model_cpu() if native else get_model(_DPA4_CONFIG)
    output = tmp_path / "nlist.pte"
    with pytest.raises(ValueError, match="requires all neighbors within the cutoff"):
        deserialize_to_file(
            str(output), {"model": model.serialize()}, lower_kind="nlist"
        )
    assert not output.exists()


@pytest.mark.parametrize("bridging", ["none", "ZBL"])
def test_dpa4_freeze_lower_selection(tmp_path: Path, bridging: str) -> None:
    """Plain and bridged checkpoints require graph input at the freeze entry point."""
    from deepmd.pt_expt.entrypoints.main import (
        freeze,
    )
    from deepmd.pt_expt.model.state import (
        ModelState,
    )

    config = copy.deepcopy(_DPA4_CONFIG)
    config["bridging_method"] = bridging
    model = get_model(copy.deepcopy(config)).to("cpu").eval()
    wrapper = ModelState(model, model_params=config)
    ckpt = tmp_path / "model.pt"
    torch.save({"model": wrapper.state_dict()}, ckpt)

    output = tmp_path / "frozen"
    with mock.patch(
        "deepmd.pt_expt.export.serialization.deserialize_to_file"
    ) as export:
        freeze(model=str(ckpt), output=str(output))
    export.assert_called_once()
    args, kwargs = export.call_args
    assert args[0] == str(output.with_suffix(".pt2"))
    assert kwargs["lower_kind"] == "auto"

    with pytest.raises(ValueError, match="requires all neighbors within the cutoff"):
        freeze(model=str(ckpt), output=str(output), lower_kind="nlist")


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
def test_deep_eval_graph_spin_parity(tmp_path: Path) -> None:
    """The graph archive exposes eager energies, forces, virials and spin masks."""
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

    assert ref["force_mag"].abs().max() > 1e-6

    from deepmd.pt_expt.entrypoints.main import (
        freeze,
    )
    from deepmd.pt_expt.model.state import (
        ModelState,
    )

    wrapper = ModelState(model, model_params=copy.deepcopy(NATIVE_SPIN_CONFIG))
    checkpoint = tmp_path / "model.pt"
    torch.save({"model": wrapper.state_dict()}, checkpoint)
    output = tmp_path / "frozen_native_spin"
    freeze(model=str(checkpoint), output=str(output))
    model_file = output.with_suffix(".pt2")
    with zipfile.ZipFile(model_file) as archive:
        md = json.loads(archive.read("model/extra/metadata.json"))
        assert "model/data/deepmd/forward_lower_with_comm.pt2" not in archive.namelist()
    assert md["type_map"] == NATIVE_SPIN_CONFIG["type_map"]
    assert md["lower_input_kind"] == "graph"
    assert md["is_spin"] is True
    assert md["has_comm_artifact"] is False
    assert md["has_message_passing"] is True
    assert md["ntypes_spin"] == 1
    assert md["use_spin"] == [True, False]
    assert {"atom_energy", "energy", "force", "virial", "force_mag"} <= set(
        md["output_keys"]
    )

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
    for key, actual in zip(
        ("energy", "force", "virial", "force_mag"), (e, f, v, fm), strict=True
    ):
        np.testing.assert_allclose(
            actual.reshape(-1),
            ref[key].detach().numpy().reshape(-1),
            rtol=1e-10,
            atol=1e-10,
            err_msg=key,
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
def test_native_spin_chg_spin_graph_freeze(tmp_path: Path) -> None:
    """Charge-spin conditioning stays live in the deployed native-spin program."""
    from deepmd.pt_expt.descriptor.dpa4 import (
        DescrptDPA4,
    )

    from .test_dpa4_native_spin import (
        COMBINED_CHG_SPIN_CONFIG,
    )

    cpu = torch.device("cpu")
    model = get_model(copy.deepcopy(COMBINED_CHG_SPIN_CONFIG))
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
