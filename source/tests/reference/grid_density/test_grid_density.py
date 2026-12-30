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

from deepmd.data.reader import (
    DeepmdData,
)
from deepmd.data.stat_file import (
    StatFileSpec,
    open_stat_file,
)
from deepmd.dpmodel.loss.factory import (
    build_losses,
)
from deepmd.dpmodel.loss.grid_density import (
    GridDensityLoss,
)
from deepmd.dpmodel.serialization import (
    save_dp_model,
)
from deepmd.dpmodel.train.data import (
    get_additional_data_requirement,
)
from deepmd.infer.deep_density import (
    DeepDensity,
)
from deepmd.infer.deep_eval import (
    DeepEval,
)
from deepmd.infer.model_test import (
    build_tester,
)

from ..weights import (
    reference_model,
    reference_parameters,
)

if TYPE_CHECKING:
    import torch

    from deepmd.pt_expt.model.dp_model import (
        DPModel,
    )

    GridSample = tuple[DPModel, dict[str, torch.Tensor], torch.Tensor]

ROOT = Path(__file__).parent
REFERENCE = json.loads((ROOT / "reference.json").read_text())
EXPECTED = REFERENCE["expected"]


def _data() -> DeepmdData:
    return DeepmdData(str(ROOT / "data"), shuffle_test=False, sort_atoms=False)


def _check(value: torch.Tensor, expected: float | list) -> None:
    import torch

    torch.testing.assert_close(value, value.new_tensor(expected), atol=1e-11, rtol=0)


@pytest.fixture
def sample() -> GridSample:
    """Estimate the environment moments from both frames in file order."""
    import torch

    model = reference_model(REFERENCE)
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


def test_density_objective(sample: GridSample) -> None:
    """Include isolated points and differentiate through both networks."""
    model, inputs, labels = sample
    assert model.atomic_model.observed_type is not None
    assert set(model.atomic_model.observed_type) == set(model.get_type_map()[:-1])
    for name, rows in REFERENCE["statistics"].items():
        _check(model.get_descriptor()[name][:, 0], rows)
    config = {**REFERENCE, "learning_rate": {"start_lr": 1.0}}
    loss = build_losses(config, {"Default": model})["Default"]
    output = model(**inputs)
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
    _check(model(**inputs)["density"][..., 0], EXPECTED["exclude_oxygen_grid_pair"])


def test_grid_stat_cache(
    sample: GridSample, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Restore missing query moments without replacing cached atom moments."""
    import h5py
    import torch

    model, inputs, _ = sample
    target = tmp_path / "statistics.h5"
    update = StatFileSpec(str(target))
    read = StatFileSpec(str(target), "read")
    atoms = {key: value[:1] for key, value in inputs.items() if key != "grid"}
    with open_stat_file(update) as path:
        model.compute_or_load_stat(lambda: [atoms], path)
    assert "No grid data" in caplog.text
    atom_std = model.get_descriptor()["dstd"][:-1].clone()
    original = target.read_bytes()

    def check_stats() -> None:
        std = model.get_descriptor()["dstd"]
        torch.testing.assert_close(std[:-1], atom_std)
        _check(std[-1, 0], REFERENCE["statistics"]["dstd"][-1])

    with open_stat_file(read) as path:
        model.compute_or_load_stat(lambda: [inputs], path)
    check_stats()
    assert "read-only" in caplog.text
    assert target.read_bytes() == original

    with open_stat_file(update) as path:
        model.compute_or_load_stat(lambda: [inputs], path)
    check_stats()
    with h5py.File(target, "r+") as cache:
        group = cache[" ".join(model.get_type_map())]
        block = next(item for item in group.values() if isinstance(item, h5py.Group))
        query = model.get_ntypes() - 1
        count = inputs["grid"].numel() // 3 * model.get_nnei()
        assert block[f"r_{query}"][0] == count
        assert block[f"a_{query}"][0] == 3 * count
        block[f"a_{query}"][0] = 0

    with open_stat_file(update) as path:
        model.compute_or_load_stat(lambda: [inputs], path)
    with open_stat_file(read) as path:
        model.compute_or_load_stat(lambda: pytest.fail("Unexpected resampling"), path)
    check_stats()


def test_partial_grid_mask() -> None:
    """Different point counts must give both frames equal weight."""
    import torch

    case = REFERENCE["loss_cases"]["partial_mask"]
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
    """An excluded query type contributes neither test errors nor detail rows."""
    model, _, _ = sample
    model.atomic_model.reinit_atom_exclude([model.get_ntypes() - 1])
    with DeepEval(model.eval()) as dp:
        tester = build_tester(dp, atomic=False)
        assert tester.run(_data(), "molecule", 2, str(tmp_path / "detail")) == {}
        assert not list(tmp_path.glob("detail.density.out.*"))


def test_density_inference(
    sample: GridSample,
    tmp_path: Path,
) -> None:
    """Read portable and frozen weights and vary only the query geometry."""
    from deepmd.pt_expt.export.serialization import (
        deserialize_to_file,
        serialize_model,
    )

    model, inputs, labels = sample
    record = serialize_model(model.eval(), REFERENCE["model"])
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

    for ext, save in (("dp", save_dp_model), ("pte", deserialize_to_file)):
        path = str(tmp_path / f"model.{ext}")
        save(path, record)
        with DeepEval(path) as dp:
            assert isinstance(dp, DeepDensity)
            args = (coord, box, atype[0])
            check(dp.eval(*args, grid), density)
            # The query points share the input coordinate precision before
            # promotion to the descriptor precision.
            single = coord.astype(np.float32)
            rounded = grid.astype(np.float32)
            np.testing.assert_array_equal(
                dp.eval(single, box, atype[0], grid),
                dp.eval(single, box, atype[0], rounded),
            )
            # The grid has one oxygen slot. In float32 the periodic image
            # is 0.5 from the origin. Retaining the float64 cell instead
            # places it just beyond the other oxygen and reverses the rank.
            atoms = np.array(
                [[16.8, 0, 0], [0.50000024, 0, 0], [0.25, 0.25, 0]], dtype=np.float32
            )
            cell = 17.3 * np.eye(3)
            query = np.zeros((1, 3))
            np.testing.assert_array_equal(
                dp.eval(atoms, cell, [0, 0, 1], query),
                dp.eval(atoms, cell.astype(np.float32), [0, 0, 1], query),
            )
            origin = np.zeros((1, 1, 3), dtype=np.int64)
            points = np.array([[0.125, 0.125, 0.125], [0.5, 0.6, 0.25]])
            expected = dp.eval(origin.astype(np.float64), None, [0], points)
            assert expected[0, 0] != expected[0, 1]
            np.testing.assert_array_equal(dp.eval(origin, None, [0], points), expected)
            check(dp.eval(*args, grid[:, ::-1]), density[:, ::-1])
            check(dp.eval(*args, positions), at_atoms["density"])
            check(dp.eval(coord, None, atype[0], grid), EXPECTED["without_box"])
            check(dp.eval(coord[:1], box[:1], atype[0], grid[0]), density[:1])
            check(dp.eval(*args, grid[:, repeated]), density[:, repeated])
            check(
                dp.eval(*args, grid[:, repeated], grid_batch_size=None),
                density[:, repeated],
            )
            tester = build_tester(dp, atomic=False)
            errors = tester.run(
                _data(), "molecule", len(coord), str(tmp_path / "detail")
            )
            for metric in ("mae", "rmse"):
                value, weight = errors[f"{metric}_density"]
                assert weight == density.size
                assert value == pytest.approx(
                    EXPECTED["metrics"][f"{metric}_d"], abs=1e-11
                )
            for frame in range(len(coord)):
                detail = np.loadtxt(tmp_path / f"detail.density.out.{frame}")
                check(detail[:, 0], labels[frame].cpu().numpy().reshape(-1))
                check(detail[:, 1], density[frame])


@pytest.mark.parametrize(("explicit", "expected"), [(0.0, 1e-6), (0.1, 0.1)])
def test_hybrid_grid_protection(explicit: float, expected: float) -> None:
    """Coincident queries need a common positive protection on every block."""
    from deepmd.pt_expt.model import (
        get_model,
    )

    config = REFERENCE["model"]
    left = {**config["descriptor"], "env_protection": explicit}
    right = left.copy()
    right.pop("env_protection")
    hybrid = {"type": "hybrid", "list": [left, right]}
    model = get_model({**config, "descriptor": hybrid})
    assert model.get_descriptor().get_env_protection() == expected
