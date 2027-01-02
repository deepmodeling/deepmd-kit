# SPDX-License-Identifier: LGPL-3.0-or-later
from __future__ import (
    annotations,
)

import itertools
from typing import (
    TYPE_CHECKING,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.descriptor.dpa4.network.descriptor import (
    DescrptDPA4,
)
from deepmd.dpmodel.neighbor.environment.cutoff import (
    C3CutoffEnvelope,
)
from deepmd.dpmodel.neighbor.local.exclusions import (
    PairExclusions,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
    apply_pair_exclusion,
)
from deepmd.dpmodel.stats.envelope import (
    load_or_measure_envelope_mass,
    mean_envelope_mass,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.execution.search.dense import (
    build_neighbor_graph,
)
from deepmd.tensors.array_api import (
    to_numpy_array,
)
from deepmd.tensors.device import (
    default_device,
)
from deepmd.train.prepare.stat_cache import (
    DirectoryCache,
)
from tests.cases.model_inputs.dpa4 import (
    expert_model_config,
    nio_model_config,
)
from tests.cases.model_inputs.parameters import (
    perturb_parameters,
)
from tests.cases.training.config import (
    normalize_model,
)

if TYPE_CHECKING:
    from pathlib import (
        Path,
    )


BOX = 7.0


def sample() -> list[dict[str, np.ndarray]]:
    """Return two periodic frames of 24 atoms of two types."""
    natoms = 24
    rng = np.random.default_rng(0)
    coord = rng.uniform(0.0, BOX, (2, natoms, 3))
    return [
        {
            "coord": coord.reshape(2, -1),
            "atype": rng.integers(0, 2, (2, natoms)),
            "box": np.tile(np.eye(3).reshape(1, 9) * BOX, (2, 1)),
        }
    ]


def config(rcut: float | list[float], density_floor: float | None = 2.0) -> dict:
    """Return a small two-block descriptor with attention."""
    return {
        "ntypes": 2,
        "sel": 80,
        "rcut": rcut,
        "channels": 8,
        "n_radial": 4,
        "lmax": 2,
        "l_schedule": [1, 2],
        "n_blocks": 2,
        "n_atten_head": 1,
        "random_gamma": False,
        "precision": "float64",
        "density_floor": density_floor,
        "seed": 3,
    }


def test_half_precision_preserves_sparse_mass() -> None:
    """Distant neighbors have a positive mass below the smallest FP16 value."""
    descriptor = DescrptDPA4(**{**config(6.0), "precision": "float16"})
    coord = np.array([[0.0, 0.0, 0.0, 5.9, 0.0, 0.0]])
    atype = np.array([[0, 1]])
    descriptor.compute_input_stats([{"coord": coord, "atype": atype, "box": None}])
    mass = to_numpy_array(descriptor.envelope_mass)
    assert np.all((mass > 0.0) & (mass < np.finfo(np.float16).smallest_subnormal))
    restored = DescrptDPA4.deserialize(descriptor.serialize()).cpu()
    torch.testing.assert_close(
        restored.envelope_mass, torch.from_numpy(mass), rtol=0.0, atol=0.0
    )
    for separation in (5.9, 6.1):
        coord[0, 3] = separation
        features = restored(
            torch.from_numpy(coord), torch.from_numpy(atype), torch.tensor([[[1], [0]]])
        )[0]
        assert torch.isfinite(features).all()


@pytest.mark.parametrize("heads", [0, 1])
def test_sparse_force_in_half_precision(heads: int) -> None:
    """The envelope itself can underflow even when the normalized message is large."""
    options = nio_model_config()
    options["descriptor"].update(
        lmax=1,
        channels=8,
        n_blocks=1,
        n_atten_head=heads,
        density_floor=1.0,
        seed=17,
        precision="float16",
        rcut=6.0,
    )
    options["fitting_net"].update(type="ener", precision="float32", seed=19)
    model = build(options).cpu().train()
    coord = np.array([[0.0, 0.0, 0.0, 5.98, 0.0, 0.0]])
    atype = np.array([[0, 1]])
    model.atomic_model.descriptor.compute_input_stats(
        [{"coord": coord, "atype": atype, "box": None}]
    )
    perturb_parameters(model, 47)
    options["descriptor"]["precision"] = "float32"
    reference = build(options).cpu().train()
    reference.load_state_dict(model.state_dict())
    inputs = torch.from_numpy(coord.reshape(1, 2, 3)), torch.from_numpy(atype)
    expected = forward_graph(reference, *inputs)
    actual = forward_graph(model, *inputs)
    assert expected["force"].abs().max() > 0.01
    for field in ("energy", "force", "virial"):
        torch.testing.assert_close(
            actual[field], expected[field], rtol=0.01, atol=0.001
        )
    actual["force"][0, 0, 0].backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)


def test_envelope_mass_matches_periodic_sum() -> None:
    """The measured mass is the mean squared-envelope sum over all images."""
    data = sample()
    radii = [5.0, 3.5, 5.0]
    measured, count = mean_envelope_mass(
        data, radii, exponent=5, ntypes=2, exclude_types=[]
    )
    nframes, natoms = data[0]["atype"].shape
    assert count == nframes * natoms
    envelope = C3CutoffEnvelope(rcut=max(radii), exponent=5)
    coord = data[0]["coord"].reshape(nframes, natoms, 3)
    shifts = np.array(list(itertools.product(range(-1, 2), repeat=3))) * BOX
    expected = np.zeros(len(radii))
    for frame in coord:
        separation = (
            frame[None, :, None, :] + shifts[None, None] - frame[:, None, None, :]
        )
        distance = np.linalg.norm(separation, axis=-1).reshape(natoms, -1)
        distance = distance[distance > 1e-9].reshape(natoms, -1)
        for index, radius in enumerate(radii):
            inside = distance < radius
            expected[index] += np.sum(
                envelope.call(distance, rcut=radius) ** 2 * inside
            )
    np.testing.assert_allclose(measured, expected / (nframes * natoms), rtol=1e-12)


@pytest.mark.parametrize("rcut", [4.0, [3.0, 4.0]])
def test_statistics_set_floor(rcut: float | list[float]) -> None:
    """The null attention mass starts at the measured density floor."""
    data = sample()
    radii = rcut if isinstance(rcut, list) else [rcut, rcut]
    expected, _ = mean_envelope_mass(
        data, radii, exponent=5, ntypes=2, exclude_types=[]
    )
    descriptor = DescrptDPA4(**config(rcut))
    descriptor.compute_input_stats(data)
    np.testing.assert_allclose(
        to_numpy_array(descriptor.envelope_mass), expected, rtol=1e-12
    )
    for block, mass in zip(descriptor.blocks, expected, strict=True):
        raw = to_numpy_array(block.so2_conv.adamw_attn_z_bias_raw)
        null_mass = np.logaddexp(0.0, raw)
        np.testing.assert_allclose(null_mass, np.full_like(null_mass, 2.0 * mass))
    restored = DescrptDPA4.deserialize(descriptor.serialize())
    np.testing.assert_array_equal(
        to_numpy_array(restored.envelope_mass),
        to_numpy_array(descriptor.envelope_mass),
    )


def test_statistics_file_records_measurement(tmp_path: Path) -> None:
    """A recorded measurement is read back without sampling the data again."""
    data = sample()
    options = {"radii": [3.0, 4.0], "exponent": 5, "ntypes": 2, "exclude_types": []}
    path = DirectoryCache(str(tmp_path), "a")
    first, count = load_or_measure_envelope_mass(lambda: data, path, **options)

    def unreachable() -> list:
        raise AssertionError("the recorded measurement must be reused")

    recorded, recorded_count = load_or_measure_envelope_mass(
        unreachable, path, **options
    )
    np.testing.assert_array_equal(recorded, first)
    assert recorded_count == count
    (entry,) = tmp_path.glob("dpa4_envelope_mass_*")
    for invalid in ([3, 0.125], [3, np.nan, 1], [0.5, 1, 1], [3, 0, 1]):
        (path / entry.name).save_numpy(np.asarray(invalid))
        with pytest.raises(ValueError, match="Invalid envelope statistics"):
            load_or_measure_envelope_mass(
                unreachable, DirectoryCache(str(tmp_path), "r"), **options
            )
        repaired, samples = load_or_measure_envelope_mass(lambda: data, path, **options)
        np.testing.assert_array_equal(repaired, first)
        assert samples == count
    options["radii"] = [3.5, 4.0]
    with pytest.raises(FileNotFoundError, match="dpa4_envelope_mass_"):
        load_or_measure_envelope_mass(
            unreachable, DirectoryCache(str(tmp_path), "r"), **options
        )
    other, _ = load_or_measure_envelope_mass(lambda: data, path, **options)
    assert not np.array_equal(other, first)


def test_unset_floor_keeps_the_state() -> None:
    """Without ``density_floor`` the descriptor has no measured state."""
    descriptor = DescrptDPA4(**config(4.0, density_floor=None))
    descriptor.compute_input_stats(sample())
    assert "envelope_mass" not in descriptor.state_dict()
    assert "envelope_mass" not in descriptor.serialize()["@variables"]


def test_envelope_mass_is_the_training_degree() -> None:
    """The measurement equals the mean degree of the forward pass.

    The model-level exclusion removes the (1, 2) pairs and the
    descriptor-level exclusion the (0, 1) pairs from the degree, and no
    neighbor capacity limits it.
    """
    rng = np.random.default_rng(5)
    coord = rng.uniform(0.0, BOX, (1, 30, 3))
    atype = rng.integers(0, 3, (1, 30))
    box = np.eye(3).reshape(1, 9) * BOX
    system = {
        "coord": coord.reshape(1, -1),
        "atype": atype,
        "box": box,
        "pair_exclude_types": [(1, 2)],
    }
    measured, count = mean_envelope_mass(
        [system], [4.0], exponent=5, ntypes=3, exclude_types=[(0, 1)]
    )
    options = {**config(4.0), "ntypes": 3, "sel": 4, "exclude_types": [(0, 1), (1, 2)]}
    descriptor = DescrptDPA4(**options).to(default_device()).eval()
    numpy_graph = build_neighbor_graph(coord, atype, box, 4.0)
    graph = NeighborGraph(
        **{
            name: torch.as_tensor(getattr(numpy_graph, name), device=default_device())
            for name in ("n_node", "edge_index", "edge_vec", "edge_mask")
        }
    )
    seen = []

    def capture(module: torch.nn.Module, args: tuple) -> None:
        seen.append(args[1])

    handle = descriptor.blocks[0].register_forward_pre_hook(capture)
    try:
        descriptor.call_graph(
            graph, torch.as_tensor(atype.reshape(-1), device=default_device())
        )
    finally:
        handle.remove()
    assert count == 30
    np.testing.assert_allclose(measured[0], seen[0].deg.mean().item(), rtol=1e-10)


def _dense_envelope_mass(
    system: dict,
    radii: list[float],
    ntypes: int,
    exclude_types: list[tuple[int, int]],
) -> tuple[np.ndarray, int]:
    """Return the mean envelope mass read from the dense carry-all neighbor graph."""
    envelope = C3CutoffEnvelope(rcut=max(radii), exponent=5)
    atype = system["atype"]
    nframes, nloc = atype.shape
    excluded = PairExclusions(ntypes, [*exclude_types, *system["pair_exclude_types"]])
    graph = build_neighbor_graph(
        system["coord"].reshape(nframes, nloc, 3),
        atype,
        system.get("box"),
        max(radii),
    )
    graph = apply_pair_exclusion(graph, np.maximum(atype.reshape(-1), 0), excluded)
    keep = np.asarray(graph.edge_mask).astype(bool)
    center = np.asarray(graph.edge_index)[1][keep]
    distance = np.linalg.norm(np.asarray(graph.edge_vec)[keep], axis=-1)
    counted = atype.reshape(-1) >= 0
    mass = np.zeros(len(radii))
    for index, radius in enumerate(radii):
        weight = envelope.call(distance, rcut=radius) ** 2
        degree = np.bincount(center, weights=weight, minlength=nframes * nloc)
        mass[index] = degree[counted].sum()
    return mass / counted.sum(), int(counted.sum())


@pytest.mark.parametrize(
    ("cell", "padding"),
    [
        (np.diag([7.0, 7.0, 7.0]), 0),
        (np.array([[7.0, 0.0, 0.0], [1.5, 6.5, 0.0], [0.5, 1.0, 7.5]]), 3),
        (None, 2),
        (np.diag([3.0, 3.0, 3.0]), 1),
        (np.array([[3.2, 0.0, 0.0], [1.4, 2.8, 0.0], [0.9, 0.7, 3.1]]), 1),
    ],
    ids=[
        "orthorhombic",
        "triclinic_padded",
        "non_periodic_padded",
        "cell_below_cutoff",
        "triclinic_below_cutoff",
    ],
)
def test_envelope_mass_matches_dense_graph(
    cell: np.ndarray | None, padding: int
) -> None:
    """The k-d tree neighbor search reproduces the dense neighbor graph.

    Cells smaller than the cutoff need several periodic images per direction.

    Model-level and descriptor-level pair exclusions are both active, and the
    padding atoms (negative type) are neither centers nor neighbors.
    """
    rng = np.random.default_rng(1)
    nframes, nloc = 2, 24
    if cell is None:
        coord = rng.uniform(0.0, 8.0, (nframes, nloc, 3))
    else:
        coord = rng.uniform(0.0, 1.0, (nframes, nloc, 3)) @ cell
    atype = rng.integers(0, 3, (nframes, nloc))
    if padding:
        atype[:, -padding:] = -1
    system = {
        "coord": coord.reshape(nframes, -1),
        "atype": atype,
        "pair_exclude_types": [(1, 2)],
    }
    if cell is not None:
        system["box"] = np.tile(cell.reshape(1, 9), (nframes, 1))
    radii = [3.0, 4.5]
    measured, count = mean_envelope_mass(
        [system],
        radii,
        exponent=5,
        ntypes=3,
        exclude_types=[(0, 1)],
    )
    expected, expected_count = _dense_envelope_mass(system, radii, 3, [(0, 1)])
    assert count == expected_count
    np.testing.assert_allclose(measured, expected, rtol=1e-12)


def test_sharing_keeps_the_task_and_merges_the_envelope_mass() -> None:
    def descriptor() -> DescrptDPA4:
        config = expert_model_config({}, {}, vacuum_ref=False)
        config["descriptor"]["density_floor"] = 0.5
        params = normalize_model(config)
        params["type"] = "standard"
        model = build(params).cpu().eval()
        assert not model.atomic_model.fitting_net.needs_vacuum_descriptor()
        return model.atomic_model.descriptor

    base, replica = descriptor(), descriptor()
    base.envelope_mass[...] = 2.0
    base.envelope_count = 100.0
    replica.envelope_mass[...] = 5.0
    replica.envelope_count = 50.0
    replica.share_params(base, 0, model_prob=2.0)
    # (100 * 2 + 2 * 50 * 5) / (100 + 2 * 50)
    assert (replica.envelope_mass == 3.5).all()
    assert replica.envelope_mass is base.envelope_mass
    null_mass = base.blocks[0].so2_conv.adamw_attn_z_bias_raw
    assert null_mass is not None
    torch.testing.assert_close(
        torch.nn.functional.softplus(null_mass),
        torch.full_like(null_mass, 0.5 * 3.5),
        rtol=1e-6,
        atol=0.0,
    )
    # The networks and the router are shared; the task is the replica's own.
    for name in ("blocks", "expert_router"):
        source = dict(getattr(base, name).named_parameters())
        target = dict(getattr(replica, name).named_parameters())
        assert source and source.keys() == target.keys()
        assert all(target[key] is value for key, value in source.items())
    assert replica.task_weight[0] is not base.task_weight[0]
    assert replica.adam_task_embedding is not base.adam_task_embedding
    # On restart, reuse the base mass without counting the replica twice.
    resumed = descriptor()
    resumed.envelope_mass[...] = 9.0
    resumed.envelope_count = 50.0
    resumed.share_params(base, 0, model_prob=2.0, resume=True)
    assert resumed.envelope_mass is base.envelope_mass
    assert (base.envelope_mass == 3.5).all()
    assert base.envelope_count == 200.0
