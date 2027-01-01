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

from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.bindings.models import (
    BaseModel,
)
from deepmd.execution.bindings.state import (
    ModelState,
)
from deepmd.execution.contract import (
    resolve_canonical_lower,
)
from deepmd.execution.programs.archive import (
    read_archive,
)
from deepmd.execution.runtime import env as _env
from deepmd.execution.runtime.device import (
    is_nvidia,
)
from deepmd.export.checkpoint import (
    export_checkpoint,
)
from deepmd.export.serialization import (
    export_model_record,
)

from ...cases.data import (
    nio,
)
from ...cases.models.canonical import (
    _CONFIG,
    _model,
)
from ...cases.models.dpa4 import (
    dpa4_model_config,
    four_atom_spin_inputs,
    jitter_zero_arrays,
)
from ...cases.models.native_spin import (
    COMBINED_CHG_SPIN_CONFIG,
    NATIVE_SPIN_CONFIG,
    build_response_model,
)
from ..support.dpa4_parity import (
    check_inversion,
    perturb_parameters,
)
from ..support.energy import (
    _assert_spin_outputs,
)
from .export_helpers import (
    graph_example,
    graph_from_sample,
    trace_model,
)

if TYPE_CHECKING:
    from pathlib import (
        Path,
    )


def _to_artifact_device(*tensors: torch.Tensor | None) -> tuple:
    """Move tensors to the compile target while the eager model stays on CPU."""
    return tuple(t if t is None else t.to(_env.DEVICE) for t in tensors)


# DPA4 operators that exist only as CUDA kernels, so a CPU graph must not
# select any of them and a CUDA graph must select all of them.
# The edge_force_virial operation also has a CPU kernel.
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
    perturb_parameters(model, 547)
    wrapper = ModelState(model, model_params=copy.deepcopy(config))
    checkpoint = tmp_path / "o3.pt"
    output = tmp_path / "o3.pte"
    torch.save({"model": wrapper.state_dict()}, checkpoint)
    export_checkpoint(str(checkpoint), str(output), lower_kind="graph", with_comm=False)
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
    keys = ("energy", "force", "virial")
    check_inversion(
        {key: torch.from_numpy(original[i]) for i, key in enumerate(keys)},
        {key: torch.from_numpy(inverted[i]) for i, key in enumerate(keys)},
    )
    for index, key in enumerate(keys):
        np.testing.assert_allclose(
            original[index].reshape(-1),
            reference[key].detach().numpy().reshape(-1),
            atol=2e-9,
            rtol=2e-9,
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

    monkeypatch.setattr(_env, "DEVICE", torch.device("cpu"))
    # The first geometry gives 10, 6 and 8 directed edges, the last gives none.
    cutoffs = [4.0, 2.5, 3.5]
    config = dpa4_model_config()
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
    export_checkpoint(
        str(checkpoint), str(archive), lower_kind="graph", with_comm=False
    )
    records = read_archive(str(archive))
    assert records.metadata["rcut"] == max(cutoffs)
    assert records.metadata["lower_input_kind"] == "graph"
    assert records.model_def_script["descriptor"]["rcut"] == cutoffs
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


def test_compact_canonical_eligibility(
    monkeypatch: pytest.MonkeyPatch, nvidia_target: torch.device
) -> None:
    """Only unbounded FP32 models without parameters or excluded pairs are eligible."""
    from deepmd.execution import (
        contract,
    )

    monkeypatch.setattr(contract, "supports_exchange", lambda device, *, compact: True)
    for variant in ("plain", "spin", "zbl"):
        model = _model(variant)
        assert resolve_canonical_lower(model, device=nvidia_target).evaluator == "graph"
        assert (
            resolve_canonical_lower(model, device=torch.device("cpu")).evaluator is None
        )
    for region, key, value in (
        ("fitting_net", "numb_fparam", 2),
        ("fitting_net", "numb_aparam", 2),
        ("descriptor", "precision", "float64"),
        (None, "pair_exclude_types", [[0, 1]]),
    ):
        config = copy.deepcopy(_CONFIG)
        (config if region is None else config[region])[key] = value
        assert (
            resolve_canonical_lower(get_model(config), device=nvidia_target).evaluator
            is None
        )

    monkeypatch.setattr(contract, "supports_exchange", lambda device, *, compact: False)
    message_passing = _model("plain")
    assert message_passing.atomic_model.has_message_passing_across_ranks()
    assert (
        resolve_canonical_lower(message_passing, device=nvidia_target).evaluator is None
    )


# The single-frame sample keeps both N and the CSR length N + 1 distinct
# from the radial width (8) and cell width (9). The first valid N is 10.
@pytest.mark.parametrize(("with_comm", "atoms_per_frame"), [(False, 127), (True, 10)])
def test_dpa4_cuda_aoti_trace_sample(
    monkeypatch: pytest.MonkeyPatch,
    nvidia_target: torch.device,
    with_comm: bool,
    atoms_per_frame: int,
) -> None:
    """Only the main graph uses the CUDA freeze profile for sampling."""
    config = dpa4_model_config()
    config["descriptor"].update(kmax=0, precision="float32")
    config["fitting_net"]["precision"] = "float32"
    # Exercise the symbolic inputs independently of the host build.
    monkeypatch.setattr(
        "deepmd.execution.programs.metadata.supports_exchange",
        lambda device, *, compact: True,
    )
    monkeypatch.setattr(
        "deepmd.execution.runtime.communication.ensure_comm_registered", lambda: None
    )
    from deepmd.export.inputs import (
        trace_inputs,
    )
    from deepmd.export.snapshot import (
        prepare_model,
        resolve_export,
    )

    snapshot = resolve_export(
        "model.pt2",
        {"model": get_model(config).serialize()},
        "graph",
        device=nvidia_target,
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
    ("backend", "env_exp"),
    [("cpu", None), ("cuda", None), ("cuda", 5), ("triton", None)],
)
def test_dpa4_export_matches_eager(
    monkeypatch: pytest.MonkeyPatch, backend: str, env_exp: int | None
) -> None:
    """Select operators for the target and replay dynamic graphs against eager CPU."""
    from deepmd.execution.kernels.dispatch import (
        operator_available,
    )
    from deepmd.execution.runtime.target import (
        kernel_target,
    )

    triton = backend == "triton"
    device = "cuda" if triton else backend
    if device == "cuda" and not (is_nvidia(_env.DEVICE) and torch.cuda.is_available()):
        pytest.skip("requires an NVIDIA GPU")
    monkeypatch.setattr(_env, "DEVICE", torch.device(device))
    required_ops = (*CUDA_ONLY_OPS, "edge_force_virial")
    if triton:
        from deepmd.execution.kernels.graph.gpu.nv.triton_force import (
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
    with kernel_target(cpu):
        record = jitter_zero_arrays(
            get_model(config).serialize(), np.random.default_rng(105 if triton else 103)
        )
        model = BaseModel.deserialize(record).to(cpu).eval()

    lower = trace_model(
        {"model": record},
        lower_kind="graph",
        aoti=True,
        do_atomic_virial=True,
    )
    targets = {str(node.target) for node in lower.program.graph.nodes}
    if triton:
        assert any("sezm_triton.edge_force_assembly" in target for target in targets)
    elif backend == "cuda":
        assert {f"deepmd.{op}.default" for op in required_ops} <= targets
    else:
        assert not any(op in name for op in CUDA_ONLY_OPS for name in targets)

    exported = lower.program.module()
    for nloc in (6, 8):
        sample = graph_example(
            model, nframes=1, nloc=nloc, dtype=torch.float64, device=cpu
        )
        with kernel_target(cpu):
            reference = graph_from_sample(sample).evaluate(
                model, {}, do_atomic_virial=True
            )
        assert reference["force"].abs().max() > 1e-6
        output = exported(*_to_artifact_device(*sample.args))
        assert all(value.device.type == device for value in output.values())
        actual = {key: value.cpu() for key, value in output.items()}
        assert all(torch.isfinite(value).all() for value in actual.values())
        assert actual["force"].abs().max() > 1e-6
        rtol, atol = (1e-10, 1e-10) if triton else (1e-4, 1e-5)
        torch.testing.assert_close(actual, reference, rtol=rtol, atol=atol)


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
        get_model(dpa4_model_config()).serialize(), np.random.default_rng(99)
    )
    model = BaseModel.deserialize(record).to("cpu").eval()
    record["descriptor"]["config"]["sel"] = [1]
    pt2_path = str(tmp_path / "dpa4.pt2")
    export_model_record(pt2_path, {"model": record})

    with zipfile.ZipFile(pt2_path) as archive:
        assert "model/data/deepmd/forward_lower_with_comm.pt2" in archive.namelist()
    meta = read_archive(pt2_path).metadata
    assert meta["has_comm_artifact"] is True
    assert meta["has_message_passing"] is True
    assert meta["type_map"] == model.get_type_map()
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
    eager_out = graph_from_sample(sample).evaluate(model, {}, do_atomic_virial=True)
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


def test_dpa4_nlist_deserialize_rejected(tmp_path: Path) -> None:
    """Neighbor-count selection would truncate the native-spin neighborhood."""
    model = build_response_model()
    output = tmp_path / "nlist.pte"
    with pytest.raises(ValueError, match="requires all neighbors within the cutoff"):
        export_model_record(
            str(output), {"model": model.serialize()}, lower_kind="nlist"
        )
    assert not output.exists()


@pytest.mark.parametrize("bridging", ["none", "ZBL"])
def test_dpa4_freeze_lower_selection(tmp_path: Path, bridging: str) -> None:
    """Plain and bridged checkpoints require graph input at the freeze entry point."""
    config = dpa4_model_config()
    config["bridging_method"] = bridging
    model = get_model(copy.deepcopy(config)).to("cpu").eval()
    wrapper = ModelState(model, model_params=config)
    ckpt = tmp_path / "model.pt"
    torch.save({"model": wrapper.state_dict()}, ckpt)

    output = tmp_path / "frozen"
    with (
        mock.patch(
            "deepmd.export.package.generate_programs",
            side_effect=RuntimeError("stop before tracing"),
        ) as generate,
        pytest.raises(RuntimeError, match="stop before tracing"),
    ):
        export_checkpoint(model=str(ckpt), output=str(output))
    prepared = generate.call_args.args[1]
    assert prepared.snapshot.package
    assert prepared.metadata["lower_input_kind"] == "graph"
    assert prepared.metadata["full_neighbor_list"] is True
    assert prepared.metadata["bounded_neighbors"] is False
    with pytest.raises(ValueError, match="requires all neighbors within the cutoff"):
        export_checkpoint(model=str(ckpt), output=str(output), lower_kind="nlist")
    assert not output.with_suffix(".pt2").exists()


def _nio_reference(
    model: torch.nn.Module, charge_spin: np.ndarray | None = None
) -> dict[str, torch.Tensor]:
    return model(
        torch.from_numpy(nio.COORDS),
        torch.tensor(nio.ATYPES, dtype=torch.int64).reshape(1, nio.NATOMS),
        torch.from_numpy(nio.SPINS),
        box=torch.from_numpy(nio.CELL),
        charge_spin=None if charge_spin is None else torch.from_numpy(charge_spin),
    )


@pytest.mark.cpu_ci
def test_deep_eval_graph_spin_parity(tmp_path: Path) -> None:
    """The graph archive exposes eager energies, forces, virials and spin masks."""
    from deepmd.infer import (
        DeepPot,
    )

    model = build_response_model()

    ref = _nio_reference(model)
    assert ref["force_mag"].abs().max() > 1e-6

    wrapper = ModelState(model, model_params=copy.deepcopy(NATIVE_SPIN_CONFIG))
    checkpoint = tmp_path / "model.pt"
    torch.save({"model": wrapper.state_dict()}, checkpoint)
    output = tmp_path / "frozen_native_spin"
    export_checkpoint(model=str(checkpoint), output=str(output))
    model_file = output.with_suffix(".pt2")
    with zipfile.ZipFile(model_file) as archive:
        assert "model/data/deepmd/forward_lower_with_comm.pt2" not in archive.namelist()
    md = read_archive(str(model_file)).metadata
    assert md["type_map"] == NATIVE_SPIN_CONFIG["type_map"]
    assert md["lower_input_kind"] == "graph"
    assert md["is_spin"] is True
    assert md["spin_scheme"] == "native"
    assert md["bounded_neighbors"] is False
    assert "virtual_scale" not in md
    assert md["has_comm_artifact"] is False
    assert md["has_message_passing"] is True
    assert md["ntypes_spin"] == 1
    assert md["use_spin"] == [True, False]
    assert {"atom_energy", "energy", "force", "virial", "force_mag"} <= set(
        md["output_keys"]
    )

    dp = DeepPot(str(model_file), auto_batch_size=False)
    assert dp.has_spin
    first = dp.eval(
        nio.COORDS,
        nio.CELL,
        nio.ATYPES,
        atomic=False,
        spin=nio.SPINS,
    )

    _assert_spin_outputs(first, ref, atomic=False)
    np.testing.assert_array_equal(first[-1][0, :, 0], [True] * 3 + [False] * 3)

    # Distinct geometries and spins expose cross-frame indexing errors.
    coords = np.concatenate([nio.COORDS, nio.COORDS * 1.06])
    cells = np.concatenate([nio.CELL, nio.CELL * 1.06])
    spins = np.concatenate([nio.SPINS, nio.SPINS * 0.8])
    counts = []
    for i in range(2):
        graph, _ = dp.session.graph.inputs.search.full_graph(
            coords[i : i + 1], cells[i : i + 1], nio.ATYPES, canonical=False
        )
        counts.append(int(graph.edge_mask.sum()))
    assert counts[0] != counts[1]
    batch = dp.eval(coords, cells, nio.ATYPES, spin=spins)
    second = dp.eval(coords[1:], cells[1:], nio.ATYPES, spin=spins[1:])
    for actual, first_frame, second_frame in zip(batch, first, second, strict=True):
        expected = np.concatenate([first_frame, second_frame])
        assert np.isfinite(actual).all()
        np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-10)


@pytest.mark.skipif(
    os.environ.get("CI") == "true",
    reason="AOTInductor compile is slow (minutes); run locally only by default.",
)
def test_native_spin_chg_spin_graph_freeze(tmp_path: Path) -> None:
    """Charge-spin conditioning stays live in the deployed native-spin program."""
    model = build_response_model(COMBINED_CHG_SPIN_CONFIG)
    data = {"model": model.serialize()}
    model_file = tmp_path / "dpa4_spin_chg_graph.pt2"
    export_model_record(str(model_file), data, lower_kind="graph")

    md = read_archive(str(model_file)).metadata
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
    energies = []
    for state in (np.array([[1.0, 2.0]]), np.array([[0.0, 0.0]])):
        outputs = dp.eval(
            nio.COORDS, nio.CELL, nio.ATYPES, spin=nio.SPINS, charge_spin=state
        )
        _assert_spin_outputs(outputs, _nio_reference(model, state), atomic=False)
        energies.append(outputs[0])
    assert np.max(np.abs(energies[0] - energies[1])) > 1e-10


def test_dpa4_cuda_amp_export_requires_cuda_device(
    monkeypatch: pytest.MonkeyPatch, nvidia_target: torch.device
) -> None:
    """CUDA export with DP_AMP_INFER=1 fails fast when no CUDA device is available."""
    from deepmd.execution.runtime.target import (
        kernel_target,
    )
    from deepmd.export.snapshot import (
        prepare_model,
        resolve_export,
    )
    from deepmd.export.tracing import (
        _amp_trace_device,
        trace_lower,
    )

    config = dpa4_model_config()
    config["descriptor"].update(precision="float32", channels=16, lmax=2, n_blocks=1)
    config["fitting_net"]["precision"] = "float32"
    with kernel_target(torch.device("cpu")):
        record = {
            "model": get_model(copy.deepcopy(config)).to("cpu").eval().serialize()
        }
    monkeypatch.setenv("DP_AMP_INFER", "1")
    snap = resolve_export("model.pt2", record, "graph", device=nvidia_target)
    with snap.kernel_policy(), pytest.raises(RuntimeError, match="DP_AMP_INFER=1"):
        prepared = prepare_model(snap, do_atomic_virial=True, with_comm=False)
        trace_lower(prepared)

    # Float64 descriptors never downcast under BF16 autocast, so they keep CPU tracing.
    config_f64 = copy.deepcopy(config)
    config_f64["descriptor"]["precision"] = "float64"
    config_f64["fitting_net"]["precision"] = "float64"
    with kernel_target(torch.device("cpu")):
        record_f64 = {"model": get_model(config_f64).to("cpu").eval().serialize()}
    snap_f64 = resolve_export("model.pte", record_f64, "graph", device=nvidia_target)
    with snap_f64.kernel_policy():
        prepared_f64 = prepare_model(snap_f64, do_atomic_virial=True, with_comm=False)
        assert _amp_trace_device(prepared_f64.snapshot.model, nvidia_target) is None


def test_dpa4_cuda_export_retains_triton_ops_and_amp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CUDA export binds Triton ops on CPU traces and bakes DP_AMP_INFER=1 on GPU."""
    from deepmd.execution.kernels.dpa4.gpu.nv.triton import (
        TRITON_AVAILABLE,
    )
    from deepmd.execution.runtime.target import (
        kernel_target,
    )
    from deepmd.export.snapshot import (
        prepare_model,
        resolve_export,
    )
    from deepmd.export.tracing import (
        trace_lower,
    )

    if not (TRITON_AVAILABLE and is_nvidia(_env.DEVICE) and torch.cuda.is_available()):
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
    with kernel_target(torch.device("cpu")):
        model = get_model(copy.deepcopy(config)).to("cpu").eval()
        perturb_parameters(model, 107)
        record = {"model": model.serialize()}

    # CPU-traced CUDA export must emit segment_softmax, gated_act and wigner_monomials.
    monkeypatch.setenv("DP_AMP_INFER", "0")
    monkeypatch.setenv("DP_TRITON_INFER", "1")
    monkeypatch.setenv("DP_CUDA_INFER", "0")
    snap = resolve_export("model.pt2", record, "graph", device=target)
    with snap.kernel_policy():
        prepared = prepare_model(snap, do_atomic_virial=True, with_comm=False)
        lower = trace_lower(prepared)
    targets = {str(node.target) for node in lower.program.graph.nodes}
    for op in (
        "sezm_triton.segment_softmax.default",
        "sezm_triton.gated_act.default",
        "sezm_triton.wigner_monomials.default",
    ):
        assert op in targets

    sample = graph_example(
        model, nframes=1, nloc=6, dtype=torch.float64, device=torch.device("cpu")
    )
    with kernel_target(torch.device("cpu")):
        reference = graph_from_sample(sample).evaluate(model, {}, do_atomic_virial=True)
    actual = {
        key: value.cpu()
        for key, value in lower.program.module()(
            *(t if t is None else t.to(target) for t in sample.args)
        ).items()
    }
    torch.testing.assert_close(actual, reference, rtol=1e-4, atol=1e-5)

    # DP_AMP_INFER=1 traces on CUDA and bakes bfloat16 casts into the exported graph.
    monkeypatch.setenv("DP_AMP_INFER", "1")
    snap_amp = resolve_export("model.pt2", record, "graph", device=target)
    with snap_amp.kernel_policy():
        prepared_amp = prepare_model(snap_amp, do_atomic_virial=True, with_comm=False)
        lower_amp = trace_lower(prepared_amp)
    has_bf16 = any(
        isinstance(node.meta.get("val"), torch.Tensor)
        and node.meta["val"].dtype == torch.bfloat16
        for node in lower_amp.program.graph.nodes
    )
    assert has_bf16
    with kernel_target(target):
        eager_amp = get_model(copy.deepcopy(config)).to(target).eval()
        eager_amp.load_state_dict(model.state_dict())
        sample_gpu = graph_example(
            eager_amp, nframes=1, nloc=6, dtype=torch.float64, device=target
        )
        eager_ref = {
            key: value.cpu()
            for key, value in graph_from_sample(sample_gpu)
            .evaluate(eager_amp, {}, do_atomic_virial=True)
            .items()
        }
    amp_out = {
        key: value.cpu()
        for key, value in lower_amp.program.module()(*sample_gpu.args).items()
    }
    assert all(torch.isfinite(value).all() for value in amp_out.values())
    torch.testing.assert_close(
        amp_out["energy"], eager_ref["energy"], rtol=1e-3, atol=1e-3
    )
    torch.testing.assert_close(
        amp_out["force"], eager_ref["force"], rtol=1e-3, atol=1e-3
    )
