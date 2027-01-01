# SPDX-License-Identifier: LGPL-3.0-or-later
from __future__ import (
    annotations,
)

import copy
from typing import (
    TYPE_CHECKING,
)

import numpy as np
import pytest
import torch

from deepmd import (
    deploy,
    execution,
    infer,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.execution.binding.compact import (
    trace_canonical_graph,
)
from deepmd.execution.binding.outputs import (
    evaluate_graph_outputs,
)
from deepmd.execution.exchange.local import (
    BorderPlan,
)
from deepmd.execution.geometry.candidates import (
    build_candidates,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.execution.geometry.layout import (
    CanonicalInputs,
)
from deepmd.execution.kernels.matching.compact import (
    resolve_canonical_lower,
)
from deepmd.execution.runtime.target import (
    is_nvidia,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.cases.model_inputs.dpa4 import (
    THREE_BLOCK_CONFIG,
    three_block_model,
)
from tests.cases.model_inputs.dpa4c import (
    _compressed_config,
)
from tests.python.execution.graph_inputs.dpa4c import (
    compact_sample,
)
from tests.python.execution.graph_inputs.periodic import (
    neighbor_graph,
    periodic_images,
)
from tests.python.execution.graph_inputs.periodic_frames import (
    _CUDA,
    _SIDE,
    _assert_close,
    _frame,
)
from tests.support.execution.graph_outputs import (
    assert_graph_outputs,
)

if TYPE_CHECKING:
    from pathlib import (
        Path,
    )


_GPU = pytest.mark.skipif(
    not is_nvidia(default_device()) or not torch.cuda.is_available(),
    reason="requires an NVIDIA GPU",
)


@pytest.mark.cuda_ci
@_GPU
@pytest.mark.parametrize("channels", [8, 64])
def test_source_csr_placeholders(
    monkeypatch: pytest.MonkeyPatch, channels: int
) -> None:
    """Two-entry source CSR placeholders suppress only the per-atom virial."""
    monkeypatch.setenv("DP_CUDA_INFER", "2")
    model = build(_compressed_config(channels)).to(default_device()).eval()
    model.get_descriptor().enable_compression(min_nbor_dist=0.5)
    sample, compact = compact_sample(model)
    inputs = CanonicalInputs.from_graph(compact, atype=sample.atype)
    route = resolve_canonical_lower(model, device=default_device())
    assert route.evaluator == "dpa4c"
    program = trace_canonical_graph(
        model,
        dict(inputs.named_tensors()),
        route=route.prepare_weights(snapshot=True),
        do_atomic_virial=True,
        tracing_mode="symbolic",
        _allow_non_fake_inputs=True,
    )
    complete = program(*inputs.tensor_args())
    short = inputs._replace(
        source_row_ptr=inputs.source_row_ptr.new_zeros(2),
        source_order=inputs.source_order.new_zeros(2),
    )
    declined = program(*short.tensor_args())
    assert complete["atom_virial"].any()
    assert not declined["atom_virial"].any()
    assert declined.keys() == complete.keys()
    for key, value in complete.items():
        if key != "atom_virial":
            assert torch.equal(declined[key], value), key


@pytest.mark.cuda_ci
@_GPU
def test_multiblock_trace_reads_border_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    """The communicator and both halo tensors must reach the fused operator."""
    monkeypatch.setenv("DP_CUDA_INFER", "2")
    config = _compressed_config(32)
    config["descriptor"]["n_blocks"] = 2
    model = build(config).to(default_device()).eval()
    model.get_descriptor().enable_compression(min_nbor_dist=0.5)
    sample, compact = compact_sample(model)
    plan = BorderPlan.single_domain(default_device())
    inputs = CanonicalInputs.from_graph(
        compact,
        atype=sample.atype,
        communicator=plan.communicator,
        halo_send=plan.send_nodes,
        halo_swaps=plan.swaps,
    )
    route = resolve_canonical_lower(model, device=default_device())
    traced = trace_canonical_graph(
        model,
        dict(inputs.named_tensors()),
        route=route.prepare_weights(snapshot=True),
        do_atomic_virial=True,
        tracing_mode="symbolic",
        _allow_non_fake_inputs=True,
    )
    placeholders = {
        node.name: node for node in traced.graph.nodes if node.op == "placeholder"
    }
    for name in ("communicator", "halo_send", "halo_swaps"):
        assert any(
            user.target
            is torch.ops.deepmd.dpa4c_canonical_compress_energy_force.default
            for user in placeholders[name].users
        ), name


@pytest.mark.cuda_ci
@_GPU
def test_compact_case_embedding_with_vacuum_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The compact program reproduces a shared branch with a vacuum reference."""
    monkeypatch.setenv("DP_CUDA_INFER", "2")
    config = _compressed_config()
    config["type_map"] = ["O", "H"]
    config["fitting_net"].update({"dim_case_embd": 3, "vacuum_ref": True})
    config["preset_out_bias"] = {"energy": {"O": -3.0, "H": 0.5}}
    model = build(config).to(default_device()).eval()
    model.get_fitting_net().set_case_embd(1)
    model.get_descriptor().enable_compression(min_nbor_dist=0.5)
    sample, compact = compact_sample(model)
    reference = evaluate_graph_outputs(model, sample)
    selected = copy.deepcopy(model)
    selected.get_fitting_net().fold_case_embedding()
    selected.fold_vacuum_reference()
    route = resolve_canonical_lower(selected, device=default_device())
    assert route.evaluator == "dpa4c"
    inputs = CanonicalInputs.from_graph(compact, atype=sample.atype)
    program = trace_canonical_graph(
        selected,
        dict(inputs.named_tensors()),
        route=route.prepare_weights(snapshot=True),
        do_atomic_virial=False,
        tracing_mode="symbolic",
        _allow_non_fake_inputs=True,
    )
    assert model.get_fitting_net().dim_case_embd == 3
    assert_graph_outputs(program(*inputs.tensor_args()), reference, compact=True)


_ENERGY = ("energy", "force", "virial", "atom_energy", "atom_virial")


@pytest.mark.cuda_ci
@_CUDA
def test_sphere_freeze_nopbc(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The narrow sphere freeze preserves coordinate derivatives with separated clusters."""
    from deepmd.dpmodel.definition.presets import (
        expand_model_preset,
    )

    config = expand_model_preset(
        {
            "preset": "dpa4.5-nano-v20261111",
            "type_map": ["O", "H"],
            "descriptor": {"sel": 20, "seed": 1},
            "fitting_net": {"seed": 1},
        }
    )
    # Without periodic images, the two groups do not share an attention neighborhood.
    coords = np.array(
        [
            [12.83, 2.56, 2.18],
            [12.09, 2.87, 2.74],
            [0.25, 3.32, 1.68],
            [3.36, 3.00, 1.81],
            [3.51, 2.51, 2.60],
            [4.27, 3.22, 1.56],
        ]
    )
    types = np.array([0, 1, 1, 0, 1, 1])
    monkeypatch.setenv("DP_AMP_INFER", "0")
    with monkeypatch.context() as eager:
        eager.setenv("DP_CUDA_INFER", "0")
        eager.setenv("DP_TRITON_INFER", "0")
        model = three_block_model("plain", config, device=default_device())
        reference = forward_graph(
            model,
            torch.as_tensor(coords[None], device=default_device()),
            torch.as_tensor(types[None], device=default_device()),
            do_atomic_virial=True,
        )
    monkeypatch.setenv("DP_CUDA_INFER", "2")
    monkeypatch.setenv("DP_TRITON_INFER", "2")
    path = tmp_path / "sphere.pt2"
    request = execution.Request(outputs=_ENERGY)
    artifact = deploy.freeze(
        model, path, entries=((request, execution.Target(default_device())),)
    )
    for entry in artifact.info.entries:
        assert {"dpa4_edge_radial", "dpa4_edge_radial_backward"} <= set(
            entry.operators or ()
        )
    with infer.open_session(path) as session:
        assert session.type_map == ("O", "H")
        outputs = session.predict(AtomicFrames(coords, types), outputs=_ENERGY)
    for key in ("force", "virial"):
        assert reference[key].abs().max() > 1e-6
    for key in _ENERGY:
        actual = outputs[key]
        assert np.isfinite(actual).all(), key
        expected = reference[key].detach().cpu()
        _assert_close(torch.from_numpy(actual).reshape_as(expected), expected)


@pytest.fixture(scope="module")
def spin_archive(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Freeze the compact native-spin model once for both deployment clients."""
    archive = tmp_path_factory.mktemp("spin") / "model.pt2"
    with pytest.MonkeyPatch.context() as policy:
        policy.delenv("DP_CUDA_INFER", raising=False)
        policy.setenv("DP_AMP_INFER", "0")
        model = three_block_model("spin", device=default_device())
        deploy.freeze(model, archive)
    return archive


@pytest.mark.cuda_ci
@_CUDA
def test_compact_canonical_freeze(
    spin_archive: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Compare whole-frame and external image entries on the same magnetic frame."""
    monkeypatch.setenv("DP_AMP_INFER", "0")
    points, atype = _frame(40, seed=23)
    generator = torch.Generator(device="cpu").manual_seed(29)
    moment = torch.randn(40, 3, generator=generator).to(default_device())
    charge_spin = torch.tensor(
        [[1.0, 2.0]], dtype=torch.float64, device=default_device()
    )
    cell = _SIDE * torch.eye(3, dtype=points.dtype, device=default_device())
    with monkeypatch.context() as eager:
        eager.setenv("DP_CUDA_INFER", "0")
        eager.setenv("DP_TRITON_INFER", "0")
        model = three_block_model("spin", device=default_device())
        expected = forward_graph(
            model,
            points[None],
            atype[None],
            spin=moment[None],
            box=cell[None],
            charge_spin=charge_spin,
            do_atomic_virial=True,
        )
    assert expected["force"].abs().max() > 1e-6
    assert expected["force_mag"].abs().max() > 1e-6
    frames = AtomicFrames(
        points,
        atype,
        pbc=True,
        cell=cell,
        conditions={"spin": moment, "charge_spin": charge_spin},
    )
    # Build the directed images independently of the deployment search.
    images, owner, _ = periodic_images(points, _SIDE, model.get_rcut(), "self")
    graph = neighbor_graph(images, len(points), model.get_rcut())
    src = graph.edge_index[0]
    source = owner[src]
    shifts = ((images[src] - points[source]) / _SIDE).round().long()
    offsets = graph.destination_row_ptr[: len(points) + 1].long()
    names = (*_ENERGY, "force_mag")
    target = execution.Target(default_device(), "candidates")
    with infer.open_session(spin_archive) as session:
        assert session.type_map == tuple(THREE_BLOCK_CONFIG["type_map"])
        assert session.input_specs["charge_spin"].axes == (2,)
        assert session.input_specs["spin"].axes == ("atom", "xyz")
        whole = session.prepare(outputs=names)
        external = session.prepare(outputs=names, target=target)
        for boundaries, translations in (
            (offsets[:-1], shifts),
            (offsets, shifts[:, :2].contiguous()),
        ):
            with pytest.raises(ValueError, match="Candidate dimensions"):
                external(
                    frames, offsets=boundaries, source=source, image_shifts=translations
                )
        result = external(frames, offsets=offsets, source=source, image_shifts=shifts)
        for actual in (whole(frames), result):
            for name in names:
                _assert_close(actual[name].reshape_as(expected[name]), expected[name])
            torch.testing.assert_close(
                actual.valid("force_mag"), expected["mask_mag"].squeeze(-1)
            )


@pytest.mark.cuda_ci
@_CUDA
def test_verlet_replay(spin_archive: Path) -> None:
    """Refresh a periodic shell across a cutoff crossing and retain earlier results."""
    from unittest.mock import (
        patch,
    )

    grid = np.indices((4, 4, 4)).reshape(3, -1).T + 0.125
    types = np.arange(len(grid)) % 3
    spin = np.random.default_rng(7).normal(size=grid.shape) * 0.2
    names = ("energy", "force", "virial", "force_mag")
    outputs = []
    with (
        infer.open_session(spin_archive, neighbor_skin=1.0) as trajectory,
        infer.open_session(spin_archive) as fresh,
        patch(
            "deepmd.execution.geometry.candidates.build_candidates",
            wraps=build_candidates,
        ) as search,
    ):
        assert "spin" in trajectory.input_specs
        # The third axial images enter the cutoff as the cell contracts.
        # Distinct lattice offsets include multiple images of the same atom.
        lattice = np.indices((7, 7, 7)).reshape(3, -1).T - 3
        distance = np.linalg.norm(lattice, axis=1)
        for step, ratio in enumerate((0.35, 0.35, 0.328, 0.328, 0.328)):
            spacing = trajectory.cutoff * ratio
            box = np.eye(3) * (4 * spacing)
            live = np.count_nonzero((distance > 0) & (distance * ratio < 1))
            assert live * len(types) == (5888 if step < 2 else 7808)
            spin[0, 0] += 0.05
            frames = AtomicFrames(
                grid * spacing,
                types,
                pbc=True,
                cell=box,
                conditions={"charge_spin": [1, 2], "spin": spin},
            )
            search.reset_mock()
            result = trajectory.predict(frames, outputs=names)
            if step == 0:
                search.assert_called_once()
            elif step in (1, 3, 4):
                search.assert_not_called()
            reference = fresh.predict(frames, outputs=names)
            for name in names:
                np.testing.assert_allclose(
                    result[name], reference[name], atol=1e-5, rtol=1e-5
                )
            np.testing.assert_array_equal(result.valid("force_mag")[0], types != 2)
            outputs.append(result["energy"])
            if step == 0:
                initial = result["energy"].copy()
        assert not np.array_equal(outputs[-1], outputs[-2])
        np.testing.assert_array_equal(outputs[0], initial)
        assert not np.array_equal(outputs[-1], initial)
        assert "atom_energy" not in result and "mask" not in result
        full = trajectory.predict(frames, outputs=(*_ENERGY, "force_mag"))
        np.testing.assert_allclose(
            full["atom_energy"].sum(), result["energy"].sum(), rtol=1e-6
        )
        np.testing.assert_array_equal(full.valid("atom_energy"), True)
        assert "virial_mag" not in trajectory.output_specs
        assert "atom_virial_mag" not in trajectory.output_specs

        frames = AtomicFrames(
            np.empty((2, 0, 3)),
            types[:0],
            pbc=True,
            cell=box,
            conditions={"spin": np.empty((2, 0, 3)), "charge_spin": [[1, 2]] * 2},
        )
        shapes = {
            "energy": (2,),
            "force": (2, 0, 3),
            "virial": (2, 3, 3),
            "atom_energy": (2, 0),
            "atom_virial": (2, 0, 3, 3),
            "force_mag": (2, 0, 3),
        }
        empty = trajectory.predict(frames, outputs=tuple(shapes))
        assert empty.valid("force_mag").shape == (2, 0)
        for name, shape in shapes.items():
            assert empty[name].shape == shape
            np.testing.assert_array_equal(empty[name], 0)
