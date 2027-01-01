# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check density at independent query centers and its training objective."""

from __future__ import (
    annotations,
)

import json
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
)

import numpy as np
import pytest

from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.infer import (
    Session,
    evaluate_dataset,
    open_session,
)
from deepmd.tensors.device import (
    default_device,
)
from deepmd.train.loss.properties.grid_density import (
    GridDensityLoss,
)
from deepmd.train.loss.supervision.definition import (
    build_loss,
)
from deepmd.train.prepare.stat_cache import (
    StatFileSpec,
    open_stat_file,
)
from deepmd.train.sampling.npy.stream import (
    DeepmdData,
)
from deepmd.train.session.tasks import (
    get_additional_data_requirement,
)
from tests.python.models.outputs.reference.se_a_weights import (
    reference_model,
    reference_parameters,
)

if TYPE_CHECKING:
    import torch

    from deepmd.dpmodel.composition.evaluation.selection import (
        DPModel,
    )

    GridSample = tuple[DPModel, dict[str, torch.Tensor], torch.Tensor]

ROOT = Path(__file__).resolve().parents[1] / "grid_density"
RECORD = json.loads((ROOT / "reference.json").read_text())
EXPECTED = RECORD["expected"]


def _data() -> DeepmdData:
    return DeepmdData(str(ROOT / "data"), shuffle_test=False, sort_atoms=False)


def _check(value: torch.Tensor, expected: float | list | np.ndarray) -> None:
    import torch

    torch.testing.assert_close(value, value.new_tensor(expected), atol=1e-11, rtol=0)


@pytest.fixture
def training_sample() -> GridSample:
    """Estimate the environment moments from both frames in file order."""
    import torch

    model = reference_model(RECORD, device=default_device())
    data = _data()
    data.add_data_requirements(get_additional_data_requirement(model))
    data.add_data_requirements(GridDensityLoss().label_requirement)
    batch = data.get_test()
    device = next(model.parameters()).device
    inputs = {
        key: torch.as_tensor(batch[key], device=device)
        for key in ("coord", "grid", "box")
    }
    inputs["atype"] = torch.as_tensor(batch["type"], dtype=torch.long, device=device)
    model.compute_or_load_stat(lambda: [inputs])
    return model, inputs, torch.as_tensor(batch["density"], device=device)


def _training_scales(inputs: dict[str, torch.Tensor]) -> np.ndarray:
    """Compute angular RMS directly from the two orthorhombic cells."""
    coord = inputs["coord"].cpu().numpy().reshape(2, 24, 3)
    grid = inputs["grid"].cpu().numpy()
    lengths = inputs["box"].cpu().numpy().reshape(2, 3, 3).diagonal(axis1=1, axis2=2)
    centers = np.concatenate((coord, grid), axis=1)
    types = np.pad(
        inputs["atype"].cpu().numpy(), ((0, 0), (0, grid.shape[1])), constant_values=4
    )
    # Each species quota covers its population. Self pairs and pairs beyond
    # the cutoff occupy zero-valued slots in the 24-atom sum.
    delta = coord[:, None] - centers[:, :, None]
    cell = lengths[:, None, None]
    delta -= cell * np.rint(delta / cell)
    distance = np.linalg.norm(delta, axis=-1)
    settings = RECORD["model"]["descriptor"]
    start = settings["rcut_smth"]
    t = np.clip((distance - start) / (settings["rcut"] - start), 0.0, 1.0)
    switch = 1 - t**3 * (10 - 15 * t + 6 * t**2)
    norm = switch * distance / (distance + settings["env_protection"]) ** 2
    scales = np.array(RECORD["statistics"]["dstd"])
    for index in range(len(scales)):
        scales[index, 1:] = np.sqrt(np.mean(norm[types == index] ** 2) / 3)
    return scales


def test_density_training_statistics(training_sample: GridSample) -> None:
    """Train with fitted scales including empty atomic and query slots."""
    import torch

    model, inputs, labels = training_sample
    mean, scale = model.get_descriptor().get_stat_mean_and_stddev()
    _check(mean[:, 0], RECORD["statistics"]["davg"])
    expected = scale.new_tensor(_training_scales(inputs))[:, None].expand_as(scale)
    torch.testing.assert_close(scale, expected, atol=1e-11, rtol=0)
    output = forward_graph(model, **inputs)
    density = output["density"]
    density.retain_grad()
    loss = build_loss(RECORD["loss"], model, start_lr=1.0)
    objective, _ = loss(1.0, inputs["atype"].shape[1], output, {"density": labels})
    objective.backward()
    residual = density.detach() - labels.reshape_as(density)
    torch.testing.assert_close(objective, residual.square().mean(), atol=1e-11, rtol=0)
    torch.testing.assert_close(
        density.grad, 2 * residual / residual.numel(), atol=1e-11, rtol=0
    )


@pytest.fixture
def sample(training_sample: GridSample) -> GridSample:
    """Use the recorded centered scales for the v3 predictions and derivatives."""
    model, _, _ = training_sample
    descriptor = model.get_descriptor()
    mean, scale = descriptor.get_stat_mean_and_stddev()
    recorded = scale.new_tensor(RECORD["statistics"]["dstd"])
    centered = recorded[:, None].expand_as(scale).clone()
    descriptor.set_stat_mean_and_stddev(mean, centered)
    return training_sample


def test_density_objective(sample: GridSample) -> None:
    """Include isolated points and differentiate through both networks."""
    model, inputs, labels = sample
    assert model.atomic_model.observed_type is not None
    assert set(model.atomic_model.observed_type) == set(model.get_type_map()[:-1])
    mean, stddev = model.get_descriptor().get_stat_mean_and_stddev()
    _check(mean[:, 0], RECORD["statistics"]["davg"])
    _check(stddev[:, 0], RECORD["statistics"]["dstd"])
    loss = build_loss(RECORD["loss"], model, start_lr=1.0)
    output = forward_graph(model, **inputs)
    density = output["density"]
    _check(density[..., 0], EXPECTED["density"])
    assert output["mask"].shape == density.shape[:2]
    assert output["mask"].all()
    density.retain_grad()
    objective, metrics = loss(
        1.0, inputs["atype"].shape[1], output, {"density": labels}
    )
    objective.backward()
    _check(objective, EXPECTED["loss"])
    for name, value in EXPECTED["metrics"].items():
        _check(metrics[name], value)
    _check(density.grad, EXPECTED["grad_density"])
    for parameter, values in reference_parameters(model, EXPECTED["grad_weights"]):
        _check(parameter.grad, values)

    model.atomic_model.reinit_pair_exclude([(0, model.get_ntypes() - 1)])
    _check(
        forward_graph(model, **inputs)["density"][..., 0],
        EXPECTED["exclude_oxygen_grid_pair"],
    )


def test_density_point_order(sample: GridSample) -> None:
    """Keep repeated and isolated points valid across unequal frame sizes."""
    model, inputs, _ = sample
    grid = inputs["grid"].cpu().numpy().reshape(2, -1, 3)
    selected = [1, 2, 1]
    frames = AtomicFrames(
        inputs["coord"].cpu().numpy().reshape(2, -1, 3),
        inputs["atype"].cpu().numpy(),
        cell=inputs["box"].cpu().numpy().reshape(2, 3, 3),
        pbc=True,
        conditions={"grid": np.concatenate((grid[0, :1], grid[1, selected]))},
        point_offsets=np.array([0, 1, 4]),
    )
    with open_session(model) as session:
        result = session.predict(frames, outputs=("density",))
    reference = np.asarray(EXPECTED["density"])
    np.testing.assert_allclose(
        result["density"],
        np.r_[reference[0, 0], reference[1, selected]],
        atol=1e-11,
        rtol=0,
    )
    assert result.valid("density").all()
    np.testing.assert_array_equal(result.point_offsets, frames.point_offsets)


def test_grid_stat_cache(
    training_sample: GridSample, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Restore missing query moments without replacing cached atom moments."""
    import h5py
    import torch

    model, inputs, _ = training_sample
    query_stats = (RECORD["statistics"]["davg"][-1], _training_scales(inputs)[-1])
    target = tmp_path / "statistics.h5"
    update = StatFileSpec(str(target))
    read = StatFileSpec(str(target), "read")
    atoms = {key: value[:1].clone() for key, value in inputs.items() if key != "grid"}
    # Resampling the atoms from the grid batch would change both counts and scales.
    atoms["coord"][0, 0] += 0.25
    with open_stat_file(update) as path:
        model.compute_or_load_stat(lambda: [atoms], path)
    assert "No grid data" in caplog.text
    atom_stats = [
        tensor[:-1].clone()
        for tensor in model.get_descriptor().get_stat_mean_and_stddev()
    ]

    def check_stats(receiver: DPModel) -> None:
        stats = receiver.get_descriptor().get_stat_mean_and_stddev()
        for query, value, atom in zip(query_stats, stats, atom_stats, strict=True):
            torch.testing.assert_close(value[:-1], atom)
            _check(value[-1, 0], query)

    def check_repair(error: type[Exception], match: str) -> None:
        original = target.read_bytes()
        with open_stat_file(read) as path, pytest.raises(error, match=match):
            model.compute_or_load_stat(lambda: pytest.fail("Unexpected sampling"), path)
        assert target.read_bytes() == original
        with open_stat_file(update) as path:
            model.compute_or_load_stat(lambda: [inputs], path)
        check_stats(model)

    check_repair(ValueError, "query")
    with h5py.File(target, "r") as cache:
        group = cache[" ".join(model.get_type_map())]
        block = next(item for item in group.values() if isinstance(item, h5py.Group))
        name = block.name
    query = model.get_ntypes() - 1
    count = inputs["grid"].numel() // 3 * model.get_nnei()
    with h5py.File(target, "r+") as cache:
        cache[name][f"r_{query}"][0] = count + 1
        cache[name][f"a_{query}"][0] = 3 * (count + 1)
    check_repair(ValueError, f"r_{query}")
    for invalid in (0, 3 * count + 3):
        with h5py.File(target, "r+") as cache:
            cache[name][f"a_{query}"][0] = invalid
        check_repair(ValueError, f"a_{query}")
    with h5py.File(target, "r+") as cache:
        del cache[name][f"r_{query}"]
    check_repair(FileNotFoundError, f"r_{query}")
    with h5py.File(target, "r") as cache:
        block = cache[name]
        for species in range(query):
            slots = (atoms["atype"] == species).sum().item() * model.get_nnei()
            assert block[f"r_{species}"][0] == slots
            assert block[f"a_{species}"][0] == 3 * slots
        assert block[f"r_{query}"][0] == count
        assert block[f"a_{query}"][0] == 3 * count

    # The atom sample alone cannot reproduce the stored query observations.
    with h5py.File(target, "r+") as cache:
        del cache[name]["r_0"]
    with open_stat_file(update) as path:
        model.compute_or_load_stat(lambda: [atoms], path)
    check_stats(model)

    restored = reference_model(RECORD, device=default_device())
    repaired = target.read_bytes()
    with open_stat_file(read) as path:
        restored.compute_or_load_stat(
            lambda: pytest.fail("Unexpected resampling"), path
        )
    check_stats(restored)
    assert target.read_bytes() == repaired


def test_partial_grid_mask() -> None:
    """Different point counts must give both frames equal weight."""
    import torch

    case = RECORD["loss_cases"]["partial_mask"]
    pred = torch.tensor(case["density"], dtype=torch.float64, requires_grad=True)
    objective, metrics = GridDensityLoss()(
        1.0,
        24,
        {"density": pred, "mask": torch.tensor(case["mask"])},
        {"density": pred.new_tensor(case["label"])},
    )
    objective.backward()
    _check(objective, case["expected"]["loss"])
    _check(pred.grad, case["expected"]["grad_density"])
    for name, value in case["expected"]["metrics"].items():
        _check(metrics[name], value)


def test_excluded_grid(sample: GridSample, tmp_path: Path) -> None:
    """Excluded query rows retain their identity without contributing to errors."""
    model, _, _ = sample
    model.atomic_model.reinit_atom_exclude([model.get_ntypes() - 1])
    result = evaluate_dataset(
        model.eval(), ROOT / "data", detail_file=tmp_path / "detail"
    )
    assert not result.metrics
    rows = np.genfromtxt(tmp_path / "detail.density.out", names=True, skip_header=2)
    assert not rows["valid"].any() and not rows["compared"].any()


@pytest.mark.parametrize("extension", ["pt", "pt2"])
@pytest.mark.usefixtures("deterministic_reductions")
def test_density_inference(
    sample: GridSample,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extension: str,
) -> None:
    """Recover every query after changing its order, count and cell."""
    from tests.support.checkpoint.writing import (
        _save_pt_checkpoint,
    )

    model, inputs, labels = sample
    coord, box, grid, atype = (
        inputs[k].cpu().numpy() for k in ("coord", "box", "grid", "atype")
    )
    grid = grid.reshape(len(coord), -1, 3)
    density = np.asarray(EXPECTED["density"])
    repeated = np.arange(EXPECTED["repeated_grid"]["ngrid"]) % grid.shape[1]
    at_atoms = EXPECTED["at_atoms"]
    positions = coord.reshape(len(coord), -1, 3)[:, at_atoms["atom_indices"]]

    def check(value: np.ndarray, expected: list | np.ndarray) -> None:
        np.testing.assert_allclose(value, expected, atol=1e-11, rtol=0)

    path = tmp_path / "model.pt"
    _save_pt_checkpoint(model, RECORD["model"], path)
    if extension == "pt2":
        from deepmd import (
            deploy,
        )

        path = deploy.freeze(path, path.with_suffix(".pt2")).path

    def predict(
        session: Session,
        positions: np.ndarray,
        types: np.ndarray,
        cell: np.ndarray | None,
        queries: np.ndarray,
    ) -> np.ndarray:
        frames = AtomicFrames(
            positions,
            types,
            pbc=cell is not None,
            cell=cell,
            conditions={"grid": queries},
        )
        return session.predict(frames, outputs=("density",))["density"]

    xyz = coord.reshape(len(coord), -1, 3)
    cells = box.reshape(-1, 3, 3)
    with open_session(path) as session:
        args = (session, xyz, atype[0], cells)
        check(predict(*args, grid), density)
        shared = grid[0, :2]
        explicit = np.broadcast_to(shared, (len(coord), *shared.shape))
        check(predict(*args, shared), predict(*args, explicit))
        origin = np.zeros((1, 1, 3), dtype=np.int64)
        points = np.array([[0.125, 0.125, 0.125], [0.5, 0.6, 0.25]])
        expected = predict(
            session, origin.astype(np.float64), np.array([0]), None, points
        )
        assert expected[0, 0] != expected[0, 1]
        np.testing.assert_array_equal(
            predict(session, origin, np.array([0]), None, points), expected
        )
        check(predict(*args, grid[:, ::-1]), density[:, ::-1])
        check(predict(*args, positions), at_atoms["density"])
        check(predict(session, xyz, atype[0], None, grid), EXPECTED["without_box"])
        check(predict(session, xyz[:1], atype[0], cells[:1], grid[0]), density[:1])
        check(predict(*args, grid[:, repeated]), density[:, repeated])

        # Moving a vacancy across the frame boundary preserves both structures.
        # The query crossing its own boundary must be evaluated in the new frame.
        width = xyz.shape[1]
        queries = np.concatenate((grid[0, :1], grid[1, :4]))
        packed = AtomicFrames(
            np.concatenate((xyz[0], np.zeros((1, 3)), xyz[1])),
            np.r_[atype[0], -1, atype[1]],
            cell=cells,
            pbc=True,
            conditions={"grid": queries},
            slot_offsets=[0, width, 2 * width + 1],
            point_offsets=[0, 1, 5],
        )
        with monkeypatch.context() as limits:
            limits.setenv("DP_INFER_BATCH_SIZE", "2")
            bound = session.prepare(outputs=("density",))
            previous = bound.forward_calls
            first = session.predict(packed, outputs=("density",))
            assert bound.forward_calls - previous == 3
        packed.point_offsets[1] = len(queries)
        with pytest.raises(ValueError, match=r"at least one .*point"):
            session.predict(packed, outputs=("density",))
        packed.slot_offsets[1] += 1
        packed.point_offsets[1] = 2
        queries[1] = grid[0, 1]
        second = session.predict(packed, outputs=("density",))
        check(second["density"], np.r_[density[0, :2], density[1, 1:4]])
        np.testing.assert_array_equal(second.slot_offsets, packed.slot_offsets)
        np.testing.assert_array_equal(second.row_offsets("density"), [0, 2, 5])

        errors = evaluate_dataset(
            session, ROOT / "data", detail_file=tmp_path / "detail"
        ).metrics
        for metric in ("mae", "rmse"):
            error = errors[f"{metric}_density"]
            assert error.weight == density.size
            assert error.value == pytest.approx(
                EXPECTED["metrics"][f"{metric}_d"], abs=1e-11
            )
        detail = np.genfromtxt(
            tmp_path / "detail.density.out", names=True, skip_header=2
        )
        for frame in range(len(coord)):
            rows = detail[detail["frame"] == frame]
            np.testing.assert_array_equal(rows["point"], np.arange(len(rows)))
            check(rows["data_density"], labels[frame].cpu().numpy().reshape(-1))
            check(rows["pred_density"], density[frame])

    check(first["density"], np.r_[density[0, 0], density[1, :4]])
    np.testing.assert_array_equal(first.valid("density"), np.ones(5, dtype=bool))
    np.testing.assert_array_equal(first.slot_offsets, [0, width, 2 * width + 1])
    np.testing.assert_array_equal(first.row_offsets("density"), [0, 1, 5])
    assert not first.slot_offsets.flags.writeable
    assert not first.point_offsets.flags.writeable

    if extension == "pt2":
        from dataclasses import (
            replace,
        )

        from deepmd.deploy.package import (
            open_package,
        )

        # Restrict the same executable to isolate each batching constraint.
        monkeypatch.setenv("DP_INFER_BATCH_SIZE", "2")
        with open_package(path) as package:
            info = package.info
            assert info.independent_points
            fixed = tuple(replace(entry, frame_count=1) for entry in info.entries)
            for restricted in (
                replace(info, independent_points=False),
                replace(info, entries=fixed),
            ):
                package.info = restricted
                with open_session(package) as session:
                    bound = session.prepare(outputs=("density",))
                    values = predict(session, xyz, atype[0], cells, grid[:, :4])
                    check(values, density[:, :4])
                    assert bound.forward_calls == len(xyz)

    if extension == "pt":
        # At low interface precision both cell and grid must round with the atoms.
        # Otherwise an image of the first oxygen overtakes the second at the cutoff.
        monkeypatch.setenv("DP_INTERFACE_PREC", "low")
        with open_session(path) as session:
            atoms = np.array(
                [[16.8, 0, 0], [0.50000024, 0, 0], [0.25, 0.25, 0]], dtype=np.float32
            )
            cell = 17.3 * np.eye(3)
            query = np.zeros((1, 3))
            types = np.array([0, 0, 1])
            np.testing.assert_array_equal(
                predict(session, atoms, types, cell, query),
                predict(session, atoms, types, cell.astype(np.float32), query),
            )
            np.testing.assert_array_equal(
                predict(session, xyz.astype(np.float32), atype[0], cells, grid),
                predict(
                    session,
                    xyz.astype(np.float32),
                    atype[0],
                    cells,
                    grid.astype(np.float32),
                ),
            )


@pytest.mark.parametrize(("explicit", "expected"), [(0.0, 1e-6), (0.1, 0.1)])
def test_hybrid_grid_protection(explicit: float, expected: float) -> None:
    """Coincident queries need a common positive protection on every block."""
    from deepmd.dpmodel import (
        build,
    )

    config = RECORD["model"]
    left = {**config["descriptor"], "env_protection": explicit}
    right = left.copy()
    right.pop("env_protection")
    hybrid = {"type": "hybrid", "list": [left, right]}
    model = build({**config, "descriptor": hybrid})
    assert model.get_descriptor().get_env_protection() == expected
