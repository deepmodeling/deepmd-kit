# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4 compact graph evaluation, halo exchange and checkpoint replay."""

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
from deepmd.execution.geometry.candidates import (
    build_candidates,
)
from deepmd.execution.kernels.dpa4 import (
    selection,
)
from deepmd.execution.neighbor.canonical_graph import (
    CanonicalGraph,
    canonical_graph_from_neighbor_graph,
)
from deepmd.execution.programs.canonical import (
    evaluate_canonical,
    evaluate_canonical_graph,
    trace_canonical_graph,
)
from deepmd.execution.programs.graph import (
    GraphInputs,
    forward_graph,
)
from deepmd.execution.programs.layout import (
    CanonicalInputs,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
)
from deepmd.structures import (
    AtomicFrames,
)

from ....cases.models.canonical import (
    _CONFIG,
    _model,
)
from ..periodic import (
    compact_graph,
    neighbor_graph,
    periodic_images,
    with_guards,
)

if TYPE_CHECKING:
    from pathlib import (
        Path,
    )

    from deepmd.execution.runtime.communication import (
        BorderPlan,
    )

_CUDA = pytest.mark.skipif(
    not is_nvidia(env.DEVICE) or not torch.cuda.is_available(),
    reason="the compact canonical lower serves CUDA devices",
)


#: Box side in Å of the periodic frames, about three cutoffs.
_SIDE = 7.0
_ENERGY = ("energy", "force", "virial", "atom_energy", "atom_virial")


def _frame(owned: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Positions and types of a periodic frame of ``owned`` atoms."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    points = _SIDE * torch.rand(owned, 3, dtype=torch.float64, generator=generator)
    return points.to(env.DEVICE), (torch.arange(owned) % 3).to(env.DEVICE)


def _evaluate(
    model: torch.nn.Module,
    graph: CanonicalGraph,
    atype: torch.Tensor,
    moment: torch.Tensor | None,
    plan: BorderPlan | None = None,
) -> dict[str, torch.Tensor]:
    """The compact canonical lower of a graph with the per-atom virial."""
    charge_spin = torch.tensor([[1.0, 2.0]], dtype=torch.float64, device=env.DEVICE)
    border = (
        {}
        if plan is None
        else {
            "communicator": plan.communicator,
            "halo_send": plan.send_nodes,
            "halo_swaps": plan.swaps,
        }
    )
    return evaluate_canonical(
        model,
        atype,
        graph.n_node,
        graph.n_local,
        graph.source,
        graph.edge_vec,
        graph.destination_row_ptr,
        graph.source_row_ptr,
        graph.source_order,
        do_atomic_virial=True,
        spin=moment,
        charge_spin=charge_spin,
        **border,
    )


def _assert_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    """Compare at the precision of a float32 model, relative to the largest entry."""
    scale = max(expected.abs().max().item(), 1.0)
    torch.testing.assert_close(
        actual.double(), expected.double(), atol=2e-5 * scale, rtol=2e-5
    )


@pytest.mark.cuda_ci
@_CUDA
@pytest.mark.parametrize("variant", ["plain", "spin", "zbl"])
def test_compact_lower_matches_graph_lower(variant: str) -> None:
    """The compact lower reproduces the graph lower on the same edges."""
    model = _model(variant)
    points, atype = _frame(40, seed=7)
    images, owner, _ = periodic_images(points, _SIDE, model.get_rcut(), "self")
    neighbor = neighbor_graph(images, 40, model.get_rcut(), owner)
    moment = None
    if variant == "spin":
        generator = torch.Generator(device="cpu").manual_seed(13)
        moment = torch.randn(40, 3, generator=generator).to(env.DEVICE)
    reference = GraphInputs(
        neighbor,
        atype,
        spin=moment,
        charge_spin=torch.tensor([[1.0, 2.0]], dtype=torch.float64, device=env.DEVICE),
    ).evaluate(model, {}, do_atomic_virial=True)
    result = _evaluate(
        model, canonical_graph_from_neighbor_graph(neighbor), atype, moment
    )
    keys = ["energy", "atom_energy", "force", "virial", "atom_virial"]
    if variant == "spin":
        keys.append("force_mag")
    for key in keys:
        _assert_close(result[key], reference[key])


@pytest.mark.cuda_ci
@_CUDA
@pytest.mark.parametrize("variant", ["plain", "spin"])
@pytest.mark.parametrize("swaps", ["self", "lammps"])
def test_halo_rows_match_the_folded_frame(variant: str, swaps: str) -> None:
    """Fold halo forces and atomic virials onto their owners and compare with the periodic graph."""
    model = _model(variant)
    owned = 48
    points, atype = _frame(owned, seed=17)
    cut = model.get_rcut()
    rows, owner, plan = periodic_images(points, _SIDE, cut, swaps)
    assert rows.shape[0] > owned
    moment = halo_moment = None
    if variant == "spin":
        generator = torch.Generator(device="cpu").manual_seed(19)
        moment = torch.randn(owned, 3, generator=generator).to(env.DEVICE)
        halo_moment = moment[owner]
    reference = _evaluate(model, compact_graph(rows, owned, cut, owner), atype, moment)
    result = _evaluate(
        model,
        with_guards(compact_graph(rows, owned, cut), 5),
        atype[owner],
        halo_moment,
        plan,
    )
    _assert_close(result["energy"], reference["energy"])
    _assert_close(result["virial"], reference["virial"])
    _assert_close(result["atom_energy"][:owned], reference["atom_energy"])
    torch.testing.assert_close(result["mask"][:owned], reference["mask"])
    assert not result["atom_energy"][owned:].any()
    assert not result["mask"][owned:].any()
    keys = ["force", "atom_virial"] + (["force_mag"] if variant == "spin" else [])
    for key in keys:
        value = result[key].reshape(rows.shape[0], -1)
        folded = value.new_zeros(owned, value.shape[1]).index_add_(0, owner, value)
        _assert_close(folded, reference[key].reshape(owned, -1))


@pytest.mark.cuda_ci
@_CUDA
def test_canonical_csr_reuses_endpoint_orders(monkeypatch: pytest.MonkeyPatch) -> None:
    """A padded compact graph supplies both endpoint orders to the DPA4.5 blocks."""
    from unittest.mock import (
        patch,
    )

    from deepmd.config.presets import (
        expand_model_preset,
    )
    from deepmd.execution.kernels.dpa4 import (
        topology,
    )

    monkeypatch.setenv("DP_CUDA_INFER", "2")
    monkeypatch.setenv("DP_TRITON_INFER", "2")
    monkeypatch.setenv("DP_AMP_INFER", "0")
    config = expand_model_preset(
        {
            "preset": "dpa4.5-nano-v20261111",
            "type_map": _CONFIG["type_map"],
            "descriptor": {"sel": 40, "seed": 3},
            "fitting_net": {"seed": 3},
        }
    )
    model = _model("plain", config)
    points, atype = _frame(24, seed=7)
    graph = with_guards(compact_graph(points, 24, model.get_rcut()), 53)
    with patch.object(topology, "edge_csr", wraps=topology.edge_csr) as sort:
        expected = _evaluate(model, graph, atype, None)
        assert sort.called
        from functools import (
            partial,
        )

        monkeypatch.setattr(
            selection,
            "select_functions",
            partial(selection.select_functions, canonical=True),
        )
        sort.reset_mock()
        actual = _evaluate(model, graph, atype, None)
        sort.assert_not_called()
    assert expected["force"].abs().max() > 1e-6
    for key in ("energy", "force", "virial", "atom_virial"):
        _assert_close(actual[key], expected[key])


@pytest.mark.cuda_ci
@_CUDA
def test_sphere_freeze_nopbc(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The narrow sphere freeze preserves coordinate derivatives with separated clusters."""
    from deepmd.config.presets import (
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
        model = _model("plain", config)
        reference = forward_graph(
            model,
            torch.as_tensor(coords[None], device=env.DEVICE),
            torch.as_tensor(types[None], device=env.DEVICE),
            do_atomic_virial=True,
        )
    monkeypatch.setenv("DP_CUDA_INFER", "2")
    monkeypatch.setenv("DP_TRITON_INFER", "2")
    path = tmp_path / "sphere.pt2"
    request = execution.Request(outputs=_ENERGY)
    deploy.freeze(model, path, entries=((request, execution.Target(env.DEVICE)),))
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


@pytest.mark.cuda_ci
@_CUDA
def test_checkpointed_block_history(monkeypatch: pytest.MonkeyPatch) -> None:
    """A block's history and exchanged rows survive local recomputation."""
    from unittest.mock import (
        patch,
    )

    from deepmd.dpmodel.descriptor.dpa4_nn import (
        block,
    )

    config = copy.deepcopy(_CONFIG)
    config["descriptor"].update(l_schedule=[2, 2, 2], block_attn_res="dependent")
    monkeypatch.setenv("DP_ACT_INFER", "0")
    model = _model("plain", config)
    points, atype = _frame(36, seed=47)
    rows, owner, plan = periodic_images(points, _SIDE, model.get_rcut(), "lammps")
    graph = with_guards(compact_graph(rows, 36, model.get_rcut()), 3)
    with patch.object(block, "checkpoint", wraps=block.checkpoint) as checkpoint:
        expected = _evaluate(model, graph, atype[owner], None, plan)
        checkpoint.assert_not_called()
        monkeypatch.setenv("DP_ACT_INFER", "1")
        actual = _evaluate(_model("plain", config), graph, atype[owner], None, plan)
        checkpoint.assert_called()
    assert torch.count_nonzero(expected["force"]) > 0
    for key in ("energy", "force", "virial", "atom_virial"):
        _assert_close(actual[key], expected[key])


@pytest.fixture(scope="module")
def spin_archive(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Freeze the compact native-spin model once for both deployment clients."""
    archive = tmp_path_factory.mktemp("spin") / "model.pt2"
    with pytest.MonkeyPatch.context() as policy:
        policy.delenv("DP_CUDA_INFER", raising=False)
        policy.setenv("DP_AMP_INFER", "0")
        model = _model("spin")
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
    moment = torch.randn(40, 3, generator=generator).to(env.DEVICE)
    charge_spin = torch.tensor([[1.0, 2.0]], dtype=torch.float64, device=env.DEVICE)
    cell = _SIDE * torch.eye(3, dtype=points.dtype, device=env.DEVICE)
    with monkeypatch.context() as eager:
        eager.setenv("DP_CUDA_INFER", "0")
        eager.setenv("DP_TRITON_INFER", "0")
        model = _model("spin")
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
    target = execution.Target(env.DEVICE, "candidates")
    with infer.open_session(spin_archive) as session:
        assert session.type_map == tuple(_CONFIG["type_map"])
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


def _dpa45_branch(
    *,
    add_chg_spin_ebd: bool = True,
    descriptor_precision: str = "float32",
    fitting_precision: str = "float32",
) -> dict:
    """Compact single-block DPA4.5 v20261111 branch for canonical tracing checks."""
    from deepmd.config.presets import (
        expand_model_preset,
    )

    config = expand_model_preset(
        {
            "preset": "dpa4.5-nano-v20261111",
            "type_map": _CONFIG["type_map"],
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


def _cpu_canonical_inputs(
    rcut: float,
) -> tuple[CanonicalInputs, dict[str, torch.Tensor]]:
    points = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.1]], dtype=torch.float64
    )
    types = torch.tensor([0, 1, 2], dtype=torch.int64)
    moments = points.float() * 0.5
    charge = torch.tensor([[1.0, 2.0]], dtype=torch.float64)
    graph = compact_graph(points, 3, rcut, torch.arange(3))
    inputs = CanonicalInputs.from_graph(
        graph, atype=types, spin=moments, charge_spin=charge
    )
    return inputs, dict(inputs.named_tensors())


@pytest.mark.parametrize(
    ("second_chg_spin", "weights", "second_fitting_precision"),
    [(True, "sum", "float32"), (False, [0.3, 0.7], "float64")],
)
def test_composite_dpa4_native_spin_canonical_trace(
    monkeypatch: pytest.MonkeyPatch,
    nvidia_target: torch.device,
    second_chg_spin: bool,
    weights: str | list[float],
    second_fitting_precision: str,
) -> None:
    """Multi-DPA4 native-spin compositions trace through the generic canonical lower."""
    from deepmd.execution import (
        contract,
    )
    from deepmd.execution.contract import (
        CanonicalStatus,
        resolve_canonical_lower,
    )
    from deepmd.execution.runtime.target import (
        kernel_target,
    )

    monkeypatch.setattr(contract, "supports_exchange", lambda device, *, compact: True)
    first = _dpa45_branch(add_chg_spin_ebd=True, fitting_precision="float32")
    second = _dpa45_branch(
        add_chg_spin_ebd=second_chg_spin,
        fitting_precision=second_fitting_precision,
    )
    config = {
        "type": "linear_ener",
        "type_map": first["type_map"],
        "models": [first, second],
        "weights": weights,
    }
    model = _model("spin", config).cpu().eval()
    route = resolve_canonical_lower(model, device=nvidia_target)
    assert route.status is CanonicalStatus.SELECTED
    assert route.evaluator == "graph"

    inputs, named = _cpu_canonical_inputs(model.get_rcut())
    with kernel_target(nvidia_target, trace_levels={}):
        expected = evaluate_canonical_graph(
            model, route, inputs, do_atomic_virial=False
        )
        traced = trace_canonical_graph(
            model,
            named,
            route=route,
            do_atomic_virial=False,
            tracing_mode="symbolic",
            _allow_non_fake_inputs=True,
        )
        actual = traced(*named.values())
    torch.testing.assert_close(actual, expected)

    # Mixed FP32/FP64 descriptor composition stays on the generic fallback graph.
    fp64_config = {
        "type": "linear_ener",
        "type_map": first["type_map"],
        "models": [first, _dpa45_branch(descriptor_precision="float64")],
        "weights": "sum",
    }
    fp64_model = _model("spin", fp64_config).cpu().eval()
    assert (
        resolve_canonical_lower(fp64_model, device=nvidia_target).status
        is CanonicalStatus.FALLBACK
    )


def test_canonical_trace_preserves_fp64_condition_precision(
    monkeypatch: pytest.MonkeyPatch,
    nvidia_target: torch.device,
) -> None:
    """Live and traced canonical calls both pass FP64 charge_spin to descriptors."""
    from deepmd.execution import (
        contract,
    )
    from deepmd.execution.contract import (
        CanonicalStatus,
        resolve_canonical_lower,
    )
    from deepmd.execution.runtime.target import (
        kernel_target,
    )

    monkeypatch.setattr(contract, "supports_exchange", lambda device, *, compact: True)
    model = _model("spin", _dpa45_branch()).cpu().eval()
    descriptor = model.get_descriptor()
    monkeypatch.setattr(descriptor, "has_additive_spin_energy", lambda: True)
    seen_dtypes: list[torch.dtype | None] = []
    original = descriptor.call_graph

    def record_dtype(*args: object, **kwargs: object) -> object:
        charge_spin = kwargs.get("charge_spin")
        seen_dtypes.append(None if charge_spin is None else charge_spin.dtype)
        return original(*args, **kwargs)

    monkeypatch.setattr(descriptor, "call_graph", record_dtype)
    route = resolve_canonical_lower(model, device=nvidia_target)
    assert route.status is CanonicalStatus.SELECTED
    inputs, named = _cpu_canonical_inputs(model.get_rcut())
    with kernel_target(nvidia_target, trace_levels={}):
        expected = evaluate_canonical_graph(
            model, route, inputs, do_atomic_virial=False
        )
        traced = trace_canonical_graph(
            model,
            named,
            route=route,
            do_atomic_virial=False,
            tracing_mode="symbolic",
            _allow_non_fake_inputs=True,
        )
        actual = traced(*named.values())
    assert seen_dtypes == [torch.float64, torch.float64]
    torch.testing.assert_close(actual, expected)
