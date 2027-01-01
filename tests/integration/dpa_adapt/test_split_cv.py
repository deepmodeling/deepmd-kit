# SPDX-License-Identifier: LGPL-3.0-or-later
"""Group assignment, held-out errors and label aggregation in cross-validation."""

import json
from dataclasses import (
    dataclass,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest

from dpa_adapt import (
    DPARegressor,
)
from dpa_adapt.cv import (
    _fold_reader,
    cross_validate,
    train_test_split,
)
from dpa_adapt.data.loader import (
    load_data,
)

from .systems import (
    write_system,
)

pytestmark = pytest.mark.cpu_ci


def _make_manifest(
    tmp_path: Path, parts: list[list[str]], test: tuple[str, ...] = ()
) -> str:
    manifest = tmp_path / "split.json"
    manifest.write_text(json.dumps({"ni": {"parts": parts, "test": test}}))
    return str(manifest)


@pytest.fixture
def oer_paths(tmp_path: Path) -> list[Path]:
    """Two sets of the same three formulas, ordered by set and then formula."""
    return [
        write_system(tmp_path / batch / formula / "353")
        for batch in ("set_01", "set_02")
        for formula in ("A", "B", "Ni0.5Fe0.5O2H1")
    ]


@pytest.mark.parametrize("other", ["test", "fold"])
def test_overlapping_formulas(tmp_path: Path, other: str) -> None:
    manifest = tmp_path / "split.json"
    manifest.write_text(
        json.dumps(
            {
                "co": {"parts": [["A"], ["B"]]},
                "ni": {"test": ["A"]} if other == "test" else {"parts": [[], ["A"]]},
            }
        )
    )
    with pytest.raises(ValueError, match=r"multiple splits.*A"):
        train_test_split([object()], manifest=str(manifest))


@pytest.mark.parametrize("missing", [True, False])
def test_manifest_requires_present_groups(tmp_path: Path, missing: bool) -> None:
    systems = load_data(write_system(tmp_path / "A" / "353"))
    parts = [["absent"], ["A"]] if missing else [["A"]]
    manifest = _make_manifest(tmp_path, parts)
    with pytest.raises(ValueError, match="training and validation"):
        train_test_split(systems, manifest=manifest)
    with pytest.raises(ValueError, match="training and validation"):
        cross_validate(DPARegressor("model.pt"), systems, manifest=manifest)


def test_manifest_split(tmp_path: Path, oer_paths: list[Path]) -> None:
    systems = load_data(oer_paths)
    manifest = _make_manifest(tmp_path, [["A"], ["B"]], test=("Ni0.5Fe0.5O2H1",))
    splits = train_test_split(systems, manifest=manifest)
    assert [list(map(id, split)) for split in splits] == [
        list(map(id, systems[index::3])) for index in range(3)
    ]


def test_group_by_formula(oer_paths: list[Path]) -> None:
    systems = load_data(oer_paths)
    formulas = {
        id(system): path.parent.name
        for system, path in zip(systems, oer_paths, strict=True)
    }
    splits = train_test_split(systems, group_by="formula")
    assert {id(system) for split in splits for system in split} == set(formulas)
    for split in splits:
        assert len(split) == 2
        assert len({formulas[id(system)] for system in split}) == 1


def test_group_by_explicit_list(oer_paths: list[Path]) -> None:
    systems = load_data(oer_paths)
    a1, b1, c1, a2, b2, c2 = systems
    groups = ["x", "y", "z", "z", "x", "y"]
    splits = train_test_split(systems, group_by=groups)
    assert [len(split) for split in splits] == [2, 2, 2]
    assert {frozenset(map(id, split)) for split in splits} == {
        frozenset(map(id, pair)) for pair in [(a1, b2), (b1, c2), (c1, a2)]
    }


def test_split_requires_systems_and_groups() -> None:
    with pytest.raises(ValueError, match="one system"):
        train_test_split([], group_by="formula")
    with pytest.raises(ValueError, match="Either manifest"):
        train_test_split([object()])
    with pytest.raises(ValueError, match="no training groups"):
        train_test_split([object(), object()], group_by=["a", "b"])


@pytest.mark.parametrize("key", ["test_size", "valid_size"])
def test_invalid_size(key: str) -> None:
    for size in (-0.1, 1, float("nan")):
        with pytest.raises(ValueError, match=key):
            train_test_split([1, 2, 3], group_by=["a", "b", "c"], **{key: size})


def test_neural_strategy_unsupported() -> None:
    from dpa_adapt import (
        DPATrainer,
    )

    model = DPATrainer("model.pt")
    with pytest.raises(TypeError, match="DPARegressor"):
        cross_validate(model, [1, 2], group_by=None, cv=2)


@pytest.mark.parametrize(("cv", "groups"), [(3, ["a", "b"]), ("holdout", ["a"])])
def test_too_few_groups(cv: str | int, groups: list[str]) -> None:
    with pytest.raises(ValueError, match="at least"):
        cross_validate(DPARegressor("model.pt"), groups, group_by=groups, cv=cv)


def test_invalid_cv_options() -> None:
    model = DPARegressor("model.pt")
    with pytest.raises(ValueError, match="granularity"):
        cross_validate(model, [1, 2], group_by=None, cv=2, granularity="invalid")
    with pytest.raises(ValueError, match="cv must be"):
        cross_validate(model, [1, 2], group_by=None, cv=1)


@dataclass
class _FeatureSystem:
    """A labeled system with known features and a physical frame count."""

    features: np.ndarray
    data: dict[str, np.ndarray]

    def __len__(self) -> int:
        return len(self.features)


@pytest.fixture
def fold_model(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> DPARegressor:
    """Supply known features while exercising the tuner's actual regression pipeline."""

    def cache(systems: list, **kwargs: object) -> list[Path]:
        paths = []
        for index, system in enumerate(systems):
            path = tmp_path / f"features_{index}.npy"
            np.save(path, system.features)
            paths.append(path)
        return paths

    monkeypatch.setattr("dpa_adapt.descriptors.cache_descriptors", cache)
    return DPARegressor("model.pt", predictor="ridge")


def test_repeated_systems(fold_model: DPARegressor, tmp_path: Path) -> None:
    roots = [
        write_system(tmp_path / name, energy=np.full(3, value))
        for name, value in (("a", 0.0), ("b", 2.0))
    ]
    systems = load_data(roots * 2)
    for system in systems:
        system.features = np.ones((3, 1))
    result = cross_validate(fold_model, systems, group_by=None, cv=2)
    assert result["n_independent"] == 2
    np.testing.assert_array_equal(result["test_mae"], [2, 2])
    with pytest.raises(ValueError, match="conflicting groups"):
        train_test_split(systems, group_by=list("abcd"))


def test_scaling_uses_only_training_groups(fold_model: DPARegressor) -> None:
    from sklearn.linear_model import (
        Ridge,
    )
    from sklearn.preprocessing import (
        StandardScaler,
    )

    features = np.array([1, 2, 3, 10, 20, 30, 100, 200, 300], dtype=float)[:, None]
    labels = 2 * features[:, 0] + 3
    names = ["A", "B", "C"]
    groups = np.repeat(names, 3)
    systems = [
        _FeatureSystem(
            features=features[groups == group],
            data={"energies": labels[groups == group]},
        )
        for group in names
    ]
    scores = cross_validate(fold_model, systems, group_by=names, cv=3)
    for group, score in zip(names, scores["test_mae"], strict=True):
        valid = groups == group
        train = ~valid
        errors = []
        for population in (features[train], features):
            scaled = StandardScaler().fit(population).transform(features)
            regressor = Ridge(alpha=1.0).fit(scaled[train], labels[train])
            predicted = regressor.predict(scaled[valid])
            errors.append(np.mean(np.abs(predicted - labels[valid])))
        expected, leaked = errors
        assert not np.isclose(expected, leaked)
        assert score == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize(
    ("granularity", "expected", "label_key", "scale"),
    [("frame", [6, 3, 0], "energy", 1), ("composition", [3, 3, 0], "bandgap", 2)],
)
def test_manifest_folds(
    tmp_path: Path,
    granularity: str,
    expected: list[int],
    fold_model: DPARegressor,
    label_key: str,
    scale: int,
) -> None:
    manifest = _make_manifest(tmp_path, [["A"], ["B"], ["C"]], test=("D",))
    systems = []
    for index, values in enumerate(((0, 2, 4), (12, 2, 4))):
        for formula, value in zip("ABC", values, strict=True):
            energy = np.full(3, value, dtype=float)
            root = write_system(
                tmp_path / str(index) / formula / "353",
                energy=energy,
                bandgap=2 * energy,
            )
            (system,) = load_data(root)
            system.features = np.arange(6).reshape(3, 2)
            systems.append(system)

    # Held-out and unlisted systems have neither features nor labels for CV.
    systems.extend(
        load_data([write_system(tmp_path / name / "353") for name in ("D", "E")])
    )
    result = cross_validate(
        fold_model,
        systems,
        label_key=label_key,
        manifest=manifest,
        cv=1,  # The manifest supplies all validation folds.
        min_groups_warn=4,
        granularity=granularity,
    )
    assert result["n_independent"] == 3
    assert any("Only 3 groups." in warning for warning in result["warnings"])
    np.testing.assert_allclose(
        result["test_mae"], scale * np.array(expected), atol=1e-12
    )


@pytest.mark.parametrize("granularity", ["frame", "composition"])
def test_non_scalar_labels(fold_model: DPARegressor, granularity: str) -> None:
    systems = [
        _FeatureSystem(features=np.ones((3, 2)), data={"forces": np.zeros((3, 2, 3))})
        for _ in range(2)
    ]
    with pytest.raises(ValueError, match="one scalar per frame"):
        cross_validate(
            fold_model,
            systems,
            label_key="force",
            group_by=None,
            cv=2,
            granularity=granularity,
        )


@pytest.mark.parametrize("sizes", [(4,), (3, 1)])
def test_composition_pooling_weights_frames(
    fold_model: DPARegressor, sizes: tuple[int, ...]
) -> None:
    labels = np.array([0, 0, 0, 12])
    descriptors = np.array([[1, 2], [2, 3], [3, 4], [10, 15]])
    systems = []
    start = 0
    for size in sizes:
        rows = slice(start, start + size)
        systems.append(
            _FeatureSystem(data={"energies": labels[rows]}, features=descriptors[rows])
        )
        start += size
    read = _fold_reader(
        systems, ["A"] * len(systems), "energy", "composition", fold_model
    )
    features, targets = read({"A"})
    np.testing.assert_allclose(features, [[4, 6]])
    np.testing.assert_allclose(targets, [3])


def test_half_precision_labels(fold_model: DPARegressor) -> None:
    systems = [
        _FeatureSystem(
            features=np.ones((128, 2)),
            data={"energies": np.tile(np.array([-1024, -1104], dtype=np.float16), 64)},
        )
        for _ in range(2)
    ]
    result = cross_validate(fold_model, systems, group_by=["A", "B"], cv=2)
    np.testing.assert_allclose(result["test_r2"], [0, 0])
    np.testing.assert_allclose(result["test_mae"], [40, 40])
    read = _fold_reader(systems, ["A", "B"], "energy", "composition", fold_model)
    _, targets = read({"A"})
    np.testing.assert_array_equal(targets, [-1064])


def test_holdout_labels(fold_model: DPARegressor) -> None:
    systems = [
        _FeatureSystem(features=np.ones((4, 2)), data={"energies": np.full(4, 5.0)})
        for _ in range(2)
    ]
    constant = cross_validate(fold_model, systems, group_by=["A", "B"], cv="holdout")
    assert constant["test_mae"] == [0.0] and "r2" not in constant["aggregate"]
    systems[0].data["energies"][3] = np.nan
    with pytest.raises(ValueError, match=r"Non-finite 'energy'.*frame 3"):
        cross_validate(fold_model, systems, group_by=["A", "B"], cv="holdout")
