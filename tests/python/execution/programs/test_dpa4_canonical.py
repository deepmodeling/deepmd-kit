# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4 compact graph evaluation, halo exchange and checkpoint replay."""

from __future__ import (
    annotations,
)

import copy
import dataclasses
from typing import (
    TYPE_CHECKING,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
    attach_edge_csr,
)
from deepmd.execution.geometry.communication import (
    BorderPlan,
)
from deepmd.execution.graph import (
    GraphInputs,
)
from deepmd.execution.neighbor.canonical_graph import (
    CanonicalGraph,
    canonical_graph_from_neighbor_graph,
)
from deepmd.execution.neighbor.vesin.search import (
    is_vesin_torch_available,
)
from deepmd.execution.programs.archive import (
    read_archive,
)
from deepmd.execution.programs.contract import (
    CanonicalInputs,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
)

from ....cases.models.canonical import (
    _CONFIG,
    _model,
)

if TYPE_CHECKING:
    from pathlib import (
        Path,
    )

_CUDA = pytest.mark.skipif(
    not is_nvidia(env.DEVICE) or not torch.cuda.is_available(),
    reason="the compact canonical lower serves CUDA devices",
)


#: Box side in Å of the periodic frames, about three cutoffs.
_SIDE = 7.0


def _frame(owned: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Positions and types of a periodic frame of ``owned`` atoms."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    points = _SIDE * torch.rand(owned, 3, dtype=torch.float64, generator=generator)
    return points.to(env.DEVICE), (torch.arange(owned) % 3).to(env.DEVICE)


def _images(
    points: torch.Tensor, cut: float, swaps: str
) -> tuple[torch.Tensor, torch.Tensor, BorderPlan]:
    """Append the periodic images within reach of a frame as halo rows.

    ``"self"`` receives every image in one swap. ``"lammps"`` emulates the six
    border swaps of one process of a LAMMPS brick decomposition: the atoms
    within ``cut`` of the lower face of a dimension travel as images beyond its
    upper face, then those within ``cut`` of the upper face below the lower
    face, both chosen among the atoms present before the first swap of the
    dimension, owned or received in an earlier dimension.

    Returns the positions of every row, owned first, the owner of every row
    and the border plan that refreshes the halo rows.
    """
    owned = points.shape[0]
    if swaps == "self":
        shifts = torch.cartesian_prod(*[torch.tensor([-1.0, 0.0, 1.0])] * 3)
        shifts = _SIDE * shifts[shifts.abs().sum(-1) > 0].to(points)
        images = (points[None] + shifts[:, None]).reshape(-1, 3)
        near = (
            torch.cdist(images, points, compute_mode="donot_use_mm_for_euclid_dist")
            .amin(-1)
            .lt(cut)
        )
        local = torch.arange(owned, device=points.device)
        owner = torch.cat((local, local.repeat(shifts.shape[0])[near]))
        halo = int(near.sum())
        plan = BorderPlan(
            send_nodes=owner[owned:].to(torch.int32).contiguous(),
            swaps=torch.tensor([[0, 0, halo, halo, owned]], dtype=torch.int32),
            communicator=torch.zeros(1, dtype=torch.int64),
        )
        return torch.cat((points, images[near])), owner, plan
    rows = list(points.cpu().numpy())
    owner = list(range(owned))
    table, send = [], []
    for dimension in range(3):
        present = len(rows)
        for shift in (_SIDE, -_SIDE):
            chosen = [
                i
                for i in range(present)
                if (
                    rows[i][dimension] < cut
                    if shift > 0
                    else rows[i][dimension] >= _SIDE - cut
                )
            ]
            first = len(rows)
            for i in chosen:
                image = rows[i].copy()
                image[dimension] += shift
                rows.append(image)
                owner.append(owner[i])
            table.append([0, 0, len(chosen), len(chosen), first])
            send.extend(chosen)
    plan = BorderPlan(
        send_nodes=torch.tensor(send, dtype=torch.int32, device=points.device),
        swaps=torch.tensor(table, dtype=torch.int32),
        communicator=torch.zeros(1, dtype=torch.int64),
    )
    return (
        torch.as_tensor(np.array(rows), device=points.device),
        torch.tensor(owner, device=points.device),
        plan,
    )


def _neighbor_graph(
    points: torch.Tensor, owned: int, cut: float, owner: torch.Tensor | None
) -> NeighborGraph:
    """The destination-major graph of the rows of the first ``owned`` atoms.

    Every atom within ``cut`` of an owned atom is the source of one of its
    edges. The node set holds every atom, the rows of the others without
    edges, or, given the ``owner`` of every atom, the owned atoms alone, every
    edge then leading from the owner of its source.
    """
    # The direct distance keeps the separation of an atom from itself exact,
    # which the matrix-product form rounds to a small positive value.
    distance = torch.cdist(
        points[:owned], points, compute_mode="donot_use_mm_for_euclid_dist"
    )
    destination, source = torch.nonzero(
        (distance < cut) & (distance > 1e-8), as_tuple=True
    )
    edge_vec = (points[source] - points[destination]).to(torch.float32)
    node_count = points.shape[0]
    if owner is not None:
        source = owner[source]
        node_count = owned
    graph = NeighborGraph(
        n_node=torch.tensor([node_count], device=points.device),
        edge_index=torch.stack((source, destination)),
        edge_vec=edge_vec,
        edge_mask=torch.ones(source.shape[0], dtype=torch.bool, device=points.device),
        n_local=torch.tensor([owned], device=points.device),
    )
    return attach_edge_csr(graph, node_count, canonicalize=True)


def _compact_graph(
    points: torch.Tensor, owned: int, cut: float, owner: torch.Tensor | None
) -> CanonicalGraph:
    """The compact graph of :func:`_neighbor_graph`."""
    return canonical_graph_from_neighbor_graph(
        _neighbor_graph(points, owned, cut, owner)
    )


def _with_guards(graph: CanonicalGraph, count: int) -> CanonicalGraph:
    """The graph with ``count`` guard slots past its physical edges.

    The Kokkos builder hands over its edge arrays at their reserved extent: a
    guard slot carries a zero bond vector on node zero and lies outside every
    CSR row, the source order mapping it to itself.
    """
    storage = graph.source.shape[0]
    return dataclasses.replace(
        graph,
        source=torch.cat((graph.source, graph.source.new_zeros(count))),
        edge_vec=torch.cat((graph.edge_vec, graph.edge_vec.new_zeros(count, 3))),
        source_order=torch.cat(
            (
                graph.source_order,
                torch.arange(
                    storage, storage + count, device=graph.source_order.device
                ),
            )
        ),
    )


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
    return model.forward_lower_canonical_graph(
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


@_CUDA
@pytest.mark.parametrize("variant", ["plain", "spin", "zbl"])
def test_compact_lower_matches_graph_lower(variant: str) -> None:
    """The compact lower reproduces the graph lower on the same edges."""
    model = _model(variant)
    points, atype = _frame(40, seed=7)
    images, owner, _ = _images(points, model.get_rcut(), "self")
    neighbor = _neighbor_graph(images, 40, model.get_rcut(), owner)
    moment = None
    if variant == "spin":
        generator = torch.Generator(device="cpu").manual_seed(13)
        moment = torch.randn(40, 3, generator=generator).to(env.DEVICE)
    reference = model.forward_common_lower_graph(
        GraphInputs(
            neighbor,
            atype,
            spin=moment,
            charge_spin=torch.tensor(
                [[1.0, 2.0]], dtype=torch.float64, device=env.DEVICE
            ),
        ),
        do_atomic_virial=True,
    )
    reference = model._translate_eager_call(reference, atype, do_atomic_virial=True)
    result = _evaluate(
        model, canonical_graph_from_neighbor_graph(neighbor), atype, moment
    )
    keys = ["energy", "atom_energy", "force", "virial", "atom_virial"]
    if variant == "spin":
        keys.append("force_mag")
    for key in keys:
        _assert_close(result[key], reference[key])


@_CUDA
@pytest.mark.parametrize("variant", ["plain", "spin"])
@pytest.mark.parametrize("swaps", ["self", "lammps"])
def test_halo_rows_match_the_folded_frame(variant: str, swaps: str) -> None:
    """Fold halo forces and atomic virials onto their owners and compare with the periodic graph."""
    model = _model(variant)
    owned = 48
    points, atype = _frame(owned, seed=17)
    cut = model.get_rcut()
    rows, owner, plan = _images(points, cut, swaps)
    assert rows.shape[0] > owned
    moment = halo_moment = None
    if variant == "spin":
        generator = torch.Generator(device="cpu").manual_seed(19)
        moment = torch.randn(owned, 3, generator=generator).to(env.DEVICE)
        halo_moment = moment[owner]
    reference = _evaluate(model, _compact_graph(rows, owned, cut, owner), atype, moment)
    result = _evaluate(
        model,
        _with_guards(_compact_graph(rows, owned, cut, None), 5),
        atype[owner],
        halo_moment,
        plan,
    )
    _assert_close(result["energy"], reference["energy"])
    _assert_close(result["virial"], reference["virial"])
    _assert_close(result["atom_energy"][:owned], reference["atom_energy"])
    keys = ["force", "atom_virial"] + (["force_mag"] if variant == "spin" else [])
    for key in keys:
        value = result[key].reshape(rows.shape[0], -1)
        folded = value.new_zeros(owned, value.shape[1]).index_add_(0, owner, value)
        _assert_close(folded, reference[key].reshape(owned, -1))


@_CUDA
def test_canonical_csr_reuses_endpoint_orders(monkeypatch: pytest.MonkeyPatch) -> None:
    """A padded compact graph supplies both endpoint orders to the DPA4.5 blocks."""
    from deepmd.config.presets import (
        expand_model_preset,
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
    graph = _with_guards(_compact_graph(points, 24, model.get_rcut(), None), 53)
    descriptor = model.get_descriptor()
    geometry = descriptor._edge_geometry
    endpoints = []

    def observe(*args: object, **kwargs: object) -> object:
        cache = geometry(*args, **kwargs)
        endpoints.append(set(cache.csr_cache or {}))
        return cache

    monkeypatch.setattr(descriptor, "_edge_geometry", observe)
    expected = _evaluate(model, graph, atype, None)
    assert endpoints and not any(endpoints)
    endpoints.clear()
    descriptor.prepare_export_weights(env.DEVICE, canonical=True)
    actual = _evaluate(model, graph, atype, None)
    assert endpoints and all({"src", "dst"} <= point for point in endpoints)
    assert expected["force"].abs().max() > 1e-6
    for key in ("energy", "force", "virial", "atom_virial"):
        _assert_close(actual[key], expected[key])


@_CUDA
def test_sphere_freeze_nopbc(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The narrow sphere freeze preserves coordinate derivatives with separated clusters."""
    from deepmd.config.presets import (
        expand_model_preset,
    )
    from deepmd.export.serialization import (
        deserialize_to_file,
    )
    from deepmd.infer import (
        DeepPot,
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
        reference = model(
            torch.as_tensor(coords[None], device=env.DEVICE),
            torch.as_tensor(types[None], device=env.DEVICE),
            do_atomic_virial=True,
        )
    monkeypatch.setenv("DP_CUDA_INFER", "2")
    monkeypatch.setenv("DP_TRITON_INFER", "2")
    path = tmp_path / "sphere.pt2"
    deserialize_to_file(
        str(path), {"model": model.serialize()}, lower_kind="auto", with_comm=False
    )
    metadata = read_archive(str(path)).metadata
    assert metadata["freeze_profile"] == [127, 30]
    assert metadata["autotune_gemm"]
    outputs = DeepPot(str(path)).eval(coords, None, types, atomic=True)
    for key in ("force", "virial"):
        assert reference[key].abs().max() > 1e-6
    for key, actual in zip(
        ("energy", "force", "virial", "atom_energy", "atom_virial"),
        outputs,
        strict=True,
    ):
        assert np.isfinite(actual).all(), key
        expected = reference[key].detach().cpu()
        _assert_close(torch.from_numpy(actual).reshape_as(expected), expected)


@_CUDA
def test_checkpointed_block_history(monkeypatch: pytest.MonkeyPatch) -> None:
    """A block's history and exchanged rows survive local recomputation."""
    from unittest.mock import (
        patch,
    )

    from deepmd.execution.descriptors.dpa4_nn import (
        block,
    )

    config = copy.deepcopy(_CONFIG)
    config["descriptor"].update(l_schedule=[2, 2, 2], block_attn_res="dependent")
    monkeypatch.setenv("DP_COMPILE_INFER", "0")
    monkeypatch.setenv("DP_ACT_INFER", "0")
    model = _model("plain", config)
    points, atype = _frame(36, seed=47)
    rows, owner, plan = _images(points, model.get_rcut(), "lammps")
    graph = _with_guards(_compact_graph(rows, 36, model.get_rcut(), None), 3)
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
    from deepmd.export.serialization import (
        deserialize_to_file,
    )

    archive = tmp_path_factory.mktemp("spin") / "model.pt2"
    with pytest.MonkeyPatch.context() as policy:
        policy.delenv("DP_CUDA_INFER", raising=False)
        policy.setenv("DP_AMP_INFER", "0")
        model = _model("spin")
        deserialize_to_file(
            str(archive),
            {"model": model.serialize()},
            lower_kind="auto",
            with_comm=False,
        )
    return archive


@_CUDA
def test_compact_canonical_freeze(
    spin_archive: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """Replay both compact programs against an independently built periodic frame."""
    from torch._inductor import (
        aoti_load_package,
    )

    monkeypatch.delenv("DP_CUDA_INFER", raising=False)
    monkeypatch.setenv("DP_AMP_INFER", "0")
    points, atype = _frame(40, seed=23)
    generator = torch.Generator(device="cpu").manual_seed(29)
    moment = torch.randn(40, 3, generator=generator).to(env.DEVICE)
    charge_spin = torch.tensor([[1.0, 2.0]], dtype=torch.float64, device=env.DEVICE)
    with monkeypatch.context() as eager:
        eager.setenv("DP_CUDA_INFER", "0")
        eager.setenv("DP_TRITON_INFER", "0")
        model = _model("spin")
        expected = model(
            points[None],
            atype[None],
            moment[None],
            box=(_SIDE * torch.eye(3, dtype=points.dtype, device=env.DEVICE)).view(
                1, 9
            ),
            charge_spin=charge_spin,
            do_atomic_virial=True,
        )
    assert expected["force"].abs().max() > 1e-6
    assert expected["force_mag"].abs().max() > 1e-6
    records = read_archive(str(spin_archive), for_inference=True)
    metadata = records.metadata
    assert metadata["canonical_evaluator"] == "graph"
    assert "canonical_slab" not in metadata
    checkpoint = tmp_path / "checkpoint.pt2"
    assert records.checkpoint
    checkpoint.write_bytes(records.checkpoint)
    profile = metadata["canonical_checkpoint"]
    for schedule in ("standard", "checkpoint"):
        assert profile[f"{schedule}_bytes_per_node"] > 0
        assert profile[f"{schedule}_bytes_per_edge"] >= 0
    assert metadata["lower_input_kind"] == "dpa_canonical"
    assert not metadata["graph_replicated_domain"]
    assert metadata["graph_edge_dtype"] == "float32"
    assert metadata["canonical_requires_source_csr"]
    assert not metadata["canonical_requires_reciprocal"]
    assert metadata["has_message_passing"]
    assert metadata["dim_chg_spin"] == 2
    assert not metadata["has_comm_artifact"]
    images, owner, _ = _images(points, model.get_rcut(), "self")
    graph = _with_guards(_compact_graph(images, 40, model.get_rcut(), owner), 3)
    plan = BorderPlan.single_domain(env.DEVICE)
    inputs = CanonicalInputs.from_graph(
        graph,
        atype=atype,
        spin=moment,
        charge_spin=charge_spin,
        communicator=plan.communicator,
        halo_send=plan.send_nodes,
        halo_swaps=plan.swaps,
        n_global=graph.n_local.clone()
        if metadata.get("graph_reads_n_global")
        else None,
    ).tensor_args()
    monkeypatch.setenv("AOTI_RUNTIME_CHECK_INPUTS", "1")
    keys = ("energy", "atom_energy", "force", "virial", "atom_virial", "force_mag")
    for path in (spin_archive, checkpoint):
        runner = aoti_load_package(str(path))
        outputs = runner(*inputs)
        torch.cuda.synchronize(env.DEVICE)
        for key in keys:
            _assert_close(outputs[key].reshape(expected[key].shape), expected[key])
        for index, dim, invalid in (
            (1, 0, inputs[1][:0]),
            (3, 1, inputs[3][:, :3].contiguous()),
        ):
            malformed = list(inputs)
            malformed[index] = invalid
            with pytest.raises(RuntimeError) as exc:
                runner(*malformed)
            # AOTI reports the failing dimension on stderr or in the exception.
            message = f"input_handles[{index}]: dim value is too small at {dim}"
            assert message in f"{exc.value}\n{capfd.readouterr().err}"


@_CUDA
def test_verlet_replay(spin_archive: Path) -> None:
    """A retained shell crosses the model edge budget during graph replay."""
    from deepmd.infer import (
        DeepPot,
    )

    if not is_vesin_torch_available(env.DEVICE):
        pytest.skip(f"Vesin unavailable on {env.DEVICE}")
    dp = DeepPot(str(spin_archive), neighbor_skin=1.0)
    grid = np.indices((4, 4, 4)).reshape(3, -1).T + 0.125
    types = np.arange(len(grid)) % 3
    assert dp.has_spin
    condition = {
        "charge_spin": [1, 2],
        "spin": np.random.default_rng(7).normal(size=grid.shape) * 0.2,
    }

    # The third axial images enter the cutoff without invalidating the
    # candidate shell. The live edge count grows from 5888 to 7808.
    fresh = DeepPot(str(spin_archive))
    cache = dp.session.graph.inputs.search.verlet
    assert cache is not None
    outputs = []
    for step, ratio in enumerate((0.35, 0.35, 0.328, 0.328)):
        spacing = dp.get_rcut() * ratio
        xyz, box = grid * spacing, np.eye(3) * (4 * spacing)
        condition["spin"][0, 0] += 0.05
        result = dp.eval(xyz, box, types, **condition)
        expected = fresh.eval(xyz, box, types, **condition)
        for actual, reference in zip(result, expected, strict=True):
            np.testing.assert_allclose(actual, reference, atol=1e-5, rtol=1e-5)
        outputs.append(result[0])
        if step == 0:
            initial = result[0].copy()
            first_cell = cache.reference_cell
            generation = cache.pairs.generation
            assert 5888 <= dp.session.graph._session._capacity < 7808
        elif step == 2:
            assert cache.reference_cell is first_cell
            assert cache.pairs.generation is generation
            assert dp.session.graph._session._capacity >= 7808
    np.testing.assert_array_equal(outputs[0], initial)
    assert not np.array_equal(outputs[-1], initial)
    empty = dp.eval(
        np.empty((2, 0, 3)),
        np.repeat(box.reshape(1, 9), 2, axis=0),
        types[:0],
        spin=np.empty((2, 0, 3)),
        charge_spin=[condition["charge_spin"]] * 2,
        atomic=True,
    )
    assert [value.shape for value in empty] == [
        (2, 1),
        (2, 0, 3),
        (2, 9),
        (2, 0, 1),
        (2, 0, 9),
        (2, 0, 3),
        (2, 0, 1),
    ]
    for value in empty:
        np.testing.assert_array_equal(value, 0)
    frame = dp.predict(xyz[None], box[None], types, atomic=False, **condition)
    assert "atom_energy" not in frame and "mask" not in frame
    full = dp.predict(xyz[None], box[None], types, atomic=True, **condition)
    np.testing.assert_allclose(full["atom_energy"].sum(), result[0].sum(), rtol=1e-6)
    np.testing.assert_array_equal(full["mask"], 1)
    # The archive exposes one physical virial and no magnetic virial.
    assert "virial_mag" not in frame
    assert "atom_virial_mag" not in full
