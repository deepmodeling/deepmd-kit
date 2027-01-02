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
from deepmd.execution.binding.outputs import (
    evaluate_graph_outputs,
)
from deepmd.execution.binding.vacuum import (
    fused_atom_bias,
)
from deepmd.execution.geometry.candidates import (
    build_candidates,
)
from deepmd.execution.geometry.compact import (
    neighbor_graph_from_canonical,
)
from deepmd.execution.geometry.frames import (
    GraphInputs,
    forward_graph,
)
from deepmd.execution.kernels.dpa4c.readout import (
    dpa4c_canonical_compress_energy_force,
)
from deepmd.execution.kernels.readout.fitting import (
    fitting_operator_arguments,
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
    compact_graph,
    neighbor_graph,
    periodic_images,
)
from tests.python.execution.graph_inputs.periodic_frames import (
    _CUDA,
    _SIDE,
    _assert_close,
    _frame,
)
from tests.support.deployment.artifacts.responses import (
    assert_energy_response,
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
def test_compact_case_embedding_with_vacuum_reference(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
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
    assert model.get_fitting_net().dim_case_embd == 3
    atomic = selected.atomic_model
    values = dpa4c_canonical_compress_energy_force(
        atomic.descriptor,
        fitting_operator_arguments(atomic.fitting_net, gated=False, prepack=True),
        compact.without_source_csr(),
        sample.atype,
        fused_atom_bias(atomic, atomic),
    )
    names = (
        "energy",
        "atom_energy",
        "force",
        "virial",
        "atom_virial",
        "force_mag",
        "mask",
    )
    actual = dict(zip(names, values, strict=True))
    assert_graph_outputs(actual, reference, compact=True)
    torch.testing.assert_close(
        actual["atom_energy"], reference["energy"].double(), atol=8e-6, rtol=1e-4
    )
    torch.testing.assert_close(actual["mask"], reference["mask"].int())
    assert not actual["atom_virial"].any()

    # Isolated atoms retain the supplied per-type energy offsets after folding.
    positions = torch.zeros((2, 1, 3), dtype=torch.float64, device=default_device())
    types = torch.tensor([[0], [1]], device=default_device())
    offsets = model.get_fitting_net().bias_atom_e[:, 0].double()
    offsets = offsets + model.atomic_model.out_bias[0, :, 0].double()
    request = execution.Request(("energy", "atom_energy", "force", "virial"))
    target = execution.Target(default_device())
    artifact = deploy.freeze(
        selected, tmp_path / "vacuum.pt2", entries=((request, target),)
    )
    with deploy.load(artifact.path, request=request, target=target) as program:
        result = program(AtomicFrames(positions, types))
    assert set(result) == set(request.outputs)
    torch.testing.assert_close(result["energy"], offsets, rtol=1e-5, atol=8e-6)
    torch.testing.assert_close(
        result["atom_energy"][:, 0], offsets, rtol=1e-5, atol=8e-6
    )
    assert not result["force"].any() and not result["virial"].any()


def _spin_branch(
    *,
    add_chg_spin_ebd: bool = True,
    descriptor_precision: str = "float32",
    fitting_precision: str = "float32",
) -> dict:
    """Compact single-block DPA4.5 v20261111 branch for deployment checks."""
    from deepmd.dpmodel.definition.presets import (
        expand_model_preset,
    )

    config = expand_model_preset(
        {
            "preset": "dpa4.5-nano-v20261111",
            "type_map": THREE_BLOCK_CONFIG["type_map"],
            "descriptor": {
                "rcut": 3.0,
                "sel": 40,
                "channels": 16,
                "n_radial": 8,
                "l_schedule": [1],
                "mixing_layers": [1],
                "focus_dim": 16,
                "add_chg_spin_ebd": add_chg_spin_ebd,
                "random_gamma": False,
                "precision": descriptor_precision,
                "seed": 3,
            },
            "fitting_net": {
                "neuron": [16],
                "precision": fitting_precision,
                "seed": 3,
            },
        }
    )
    if not add_chg_spin_ebd:
        config["descriptor"].pop("default_chg_spin", None)
    return config


def _check_spin_archive(model: torch.nn.Module, path: Path) -> None:
    """Compare frame and site observables and masks with explicit graph derivatives."""
    points = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.1]]], dtype=torch.float64
    )
    types = torch.tensor([[0, 1, 2]])
    moments = points * 0.5
    charge = torch.tensor([[1.0, 2.0]], dtype=torch.float64)
    frames = AtomicFrames(
        points, types, conditions={"spin": moments, "charge_spin": charge}
    )
    graph = compact_graph(points[0], 3, model.get_rcut(), torch.arange(3))
    expected = GraphInputs(
        neighbor_graph_from_canonical(graph, 3),
        types.flatten(),
        spin=moments[0].float(),
        charge_spin=charge,
    ).evaluate(model, {}, do_atomic_virial=False, input_precision=points.dtype)
    for name in ("force", "force_mag", "atom_energy", "mask", "mask_mag"):
        expected[name] = expected[name].unsqueeze(0)
    assert expected["force_mag"].abs().max() > 0
    request = execution.Request(
        ("energy", "atom_energy", "force", "virial", "force_mag")
    )
    target = execution.Target(points.device)
    artifact = deploy.freeze(model, path, entries=((request, target),))
    for entry in artifact.info.entries:
        assert entry.operator is None
        state = next(slot for slot in entry.conditions if slot.name == "charge_spin")
        assert state.dtype == "int64" and state.axes == (2,)
    with deploy.load(path, request=request, target=target) as evaluate:
        assert_energy_response(
            evaluate(frames), expected, request.outputs, atol=1e-6, rtol=1e-5
        )


@pytest.mark.cpu_ci
@pytest.mark.parametrize(
    ("second_chg_spin", "weights", "second_fitting_precision"),
    [(True, "sum", "float32"), (False, [0.3, 0.7], "float64")],
)
def test_composite_native_spin_freeze(
    tmp_path: Path,
    second_chg_spin: bool,
    weights: str | list[float],
    second_fitting_precision: str,
) -> None:
    """Both learned branches contribute to the reopened magnetic program."""
    first = _spin_branch(add_chg_spin_ebd=True, fitting_precision="float32")
    second = _spin_branch(
        add_chg_spin_ebd=second_chg_spin,
        fitting_precision=second_fitting_precision,
    )
    config = {
        "type": "linear_ener",
        "type_map": first["type_map"],
        "models": [first, second],
        "weights": weights,
    }
    model = three_block_model("spin", config, device=default_device()).cpu().eval()
    _check_spin_archive(model, tmp_path / "composite.pt2")

    fp64_config = {
        "type": "linear_ener",
        "type_map": first["type_map"],
        "models": [first, _spin_branch(descriptor_precision="float64")],
        "weights": "sum",
    }
    fp64_model = (
        three_block_model("spin", fp64_config, device=default_device()).cpu().eval()
    )
    assert fp64_model.atomic_model.graph_edge_dtype() == "float64"
    assert not fp64_model.atomic_model.supports_canonical_graph()
    assert (
        execution.bind(
            fp64_model,
            execution.Request(("energy", "force", "force_mag")),
            execution.Target(torch.device("cpu")),
        ).kernel
        is None
    )


@pytest.mark.cpu_ci
def test_frozen_charge_spin_precision(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Keep FP64 source conditions and export the validated integer index pair."""
    model = (
        three_block_model("spin", _spin_branch(), device=default_device()).cpu().eval()
    )
    descriptor = model.get_descriptor()
    monkeypatch.setattr(descriptor, "has_additive_spin_energy", lambda: True)
    seen_dtypes: list[torch.dtype] = []
    original = type(descriptor).call_graph

    def record_dtype(*args: object, **kwargs: object) -> object:
        charge_spin = kwargs.get("charge_spin")
        assert isinstance(charge_spin, torch.Tensor)
        seen_dtypes.append(charge_spin.dtype)
        return original(*args, **kwargs)

    monkeypatch.setattr(type(descriptor), "call_graph", record_dtype)
    _check_spin_archive(model, tmp_path / "condition.pt2")
    assert seen_dtypes[0] == torch.float64
    assert all(dtype in (torch.float64, torch.int64) for dtype in seen_dtypes)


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
