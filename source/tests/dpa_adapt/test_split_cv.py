# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tests for train_test_split() and cross_validate()."""

import json
import os
import tempfile
from pathlib import (
    Path,
)

import numpy as np
import pytest

from dpa_adapt.cv import (
    _build_fold_groups,
    _extract_formula,
    _formula_to_group,
    cross_validate,
    train_test_split,
)
from dpa_adapt.data.loader import (
    load_data,
)


def _write_system(
    root: str,
    natoms: int = 2,
    nframes: int = 3,
    label_key: str = "energy",
    elements: list[str] | None = None,
):
    """Create a deepmd/npy system dir, load it, return dpdata.System."""
    if elements is None:
        elements = ["H", "O"]
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    n_atoms = len(elements)
    (root / "type.raw").write_text(
        "\n".join(str(i % n_atoms) for i in range(natoms)) + "\n"
    )
    (root / "type_map.raw").write_text("\n".join(elements) + "\n")
    sdir = root / "set.000"
    sdir.mkdir(exist_ok=True)
    np.save(sdir / "coord.npy", np.zeros((nframes, natoms * 3)))
    np.save(sdir / "box.npy", np.tile(np.eye(3).ravel(), (nframes, 1)))
    np.save(sdir / f"{label_key}.npy", np.ones((nframes, 1)))
    return load_data(str(root))[0]


def _write_oer_tree(
    tmpdir: str, formulas: list[str], nsets: int = 3, label_key: str = "energy"
) -> list:
    """Create an OER-style tree and return loaded dpdata.System objects."""
    systems = []
    for formula in formulas:
        for s in range(1, nsets + 1):
            sysdir = Path(tmpdir) / f"set_{s:02d}" / formula / "353"
            sys = _write_system(str(sysdir), natoms=10, nframes=3, label_key=label_key)
            systems.append(sys)
    return sorted(systems, key=lambda s: s._dpa_source)


def _make_manifest(
    formula_parts: list[list[str]], test: list[str], tag: str = "ni"
) -> str:
    m = {
        "meta": {"mode": "stratified", "k": len(formula_parts), "seed": 123},
        "co": {"test": [], "parts": []},
        tag: {"test": test, "parts": formula_parts},
    }
    fd, path = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    Path(path).write_text(json.dumps(m))
    return path


class TestExtractFormula:
    def test_oer_path_from_dpa_source(self, tmp_path):
        sys = _write_system(str(tmp_path / "set_01" / "Ni0.5Fe0.5O2H1" / "353"))
        assert "Ni0.5Fe0.5O2H1" in _extract_formula(sys)

    def test_formula_to_group(self, tmp_path):
        s1 = _write_system(str(tmp_path / "set_01" / "A" / "1"))
        s2 = _write_system(str(tmp_path / "set_02" / "A" / "1"))
        s3 = _write_system(str(tmp_path / "set_01" / "B" / "1"))
        groups = _formula_to_group([s1, s2, s3])
        assert groups == ["A", "A", "B"]


class TestBuildFoldGroups:
    @pytest.mark.parametrize("other", ["test", "fold"])
    def test_overlapping_formulas(self, tmp_path, other):
        manifest = tmp_path / "split.json"
        manifest.write_text(
            json.dumps(
                {
                    "co": {"parts": [["A"], ["B"]]},
                    "ni": {"test": ["A"]}
                    if other == "test"
                    else {"parts": [[], ["A"]]},
                }
            )
        )
        with pytest.raises(ValueError, match=r"multiple splits.*A"):
            _build_fold_groups(str(manifest))

    def test_three_folds(self):
        parts = [["A", "B"], ["C", "D"], ["E"]]
        path = _make_manifest(parts, test=["F"])
        folds, test = _build_fold_groups(path)
        assert len(folds) == 3
        assert folds[0] == {"A", "B"}
        assert test == {"F"}


class TestTrainTestSplit:
    def test_empty(self):
        with pytest.raises(ValueError, match="one system"):
            train_test_split([], group_by="formula")

    @pytest.fixture(autouse=True)
    def setup(self, tmp_path):
        self.tmp = tmp_path
        formulas = [f"Comp{i}" for i in range(10)]
        self.systems = _write_oer_tree(
            str(tmp_path), formulas, nsets=2, label_key="energy"
        )

    @pytest.mark.parametrize("missing", [True, False])
    def test_manifest_requires_present_groups(self, tmp_path, missing):
        formulas = _formula_to_group(self.systems)
        parts = [["absent"], formulas] if missing else [formulas]
        path = tmp_path / "manifest.json"
        path.write_text(json.dumps({"ni": {"parts": parts}}))
        with pytest.raises(ValueError, match="training and validation"):
            train_test_split(self.systems, manifest=str(path))
        with pytest.raises(ValueError, match="training and validation"):
            cross_validate(object(), self.systems, manifest=str(path))

    def test_manifest_split(self):
        parts = [
            ["Comp0", "Comp1"],
            ["Comp2", "Comp3"],
            ["Comp4", "Comp5"],
            ["Comp6", "Comp7"],
            ["Comp8"],
        ]
        mpath = _make_manifest(parts, test=["Comp9"])
        train, valid, test = train_test_split(self.systems, manifest=mpath)
        assert len(train) == 16, f"got {len(train)}"
        assert len(valid) == 2
        assert len(test) == 2
        t = set(_formula_to_group(train))
        v = set(_formula_to_group(valid))
        e = set(_formula_to_group(test))
        assert len(t & v) == 0
        assert len(t & e) == 0
        assert "Comp9" in e
        assert "Comp8" in v

    def test_group_by_formula(self):
        train, valid, test = train_test_split(
            self.systems,
            group_by="formula",
            test_size=0.1,
            valid_size=0.2,
            seed=42,
        )
        t = set(_formula_to_group(train))
        v = set(_formula_to_group(valid))
        e = set(_formula_to_group(test))
        assert len(t & v) == 0
        assert len(t & e) == 0
        assert len(v & e) == 0

    def test_group_by_explicit_list(self):
        groups = _formula_to_group(self.systems)
        train, valid, test = train_test_split(
            self.systems,
            group_by=groups,
            test_size=0.1,
            valid_size=0.1,
            seed=42,
        )
        t = set(_formula_to_group(train))
        v = set(_formula_to_group(valid))
        assert len(t & v) == 0

    def test_no_training_groups(self):
        with pytest.raises(ValueError, match="no training groups"):
            train_test_split(self.systems[:2], group_by=["a", "b"])

    @pytest.mark.parametrize("size", [-0.1, 1, float("nan")])
    @pytest.mark.parametrize("key", ["test_size", "valid_size"])
    def test_invalid_size(self, size, key):
        with pytest.raises(ValueError, match="test_size"):
            train_test_split(self.systems, group_by="formula", **{key: size})

    def test_no_group_by_raises(self):
        with pytest.raises(ValueError, match="Either manifest"):
            train_test_split(self.systems)


class TestCrossValidate:
    @pytest.fixture(autouse=True)
    def setup(self, tmp_path):
        self.tmp = tmp_path
        formulas = [f"Comp{i}" for i in range(5)]
        self.systems = _write_oer_tree(
            str(tmp_path), formulas, nsets=2, label_key="energy"
        )

    def test_expensive_cv_guard(self):
        class FakeModel:
            strategy = "finetune"
            pretrained = None
            model_branch = None
            pooling = "mean"

        with pytest.raises(ValueError, match="allow_expensive_cv"):
            cross_validate(
                FakeModel(),
                self.systems,
                label_key="energy",
                cv=3,
                group_by="formula",
            )

    @pytest.mark.parametrize("cv", [3, "holdout"])
    def test_too_few_groups(self, cv):
        with pytest.raises(ValueError, match="at least"):
            cross_validate(
                object(),
                self.systems,
                label_key="energy",
                cv=cv,
                group_by=[
                    "same" if cv == "holdout" else str(i % 2)
                    for i in range(len(self.systems))
                ],
            )

    def test_invalid_granularity(self):
        class FakeModel:
            strategy = "frozen_sklearn"
            pretrained = None
            model_branch = None
            pooling = "mean"

        with pytest.raises(ValueError, match="granularity"):
            cross_validate(
                FakeModel(),
                self.systems,
                label_key="energy",
                cv=5,
                group_by="formula",
                granularity="invalid",
            )

    def test_invalid_cv_value(self):
        class FakeModel:
            strategy = "frozen_sklearn"
            pretrained = None
            model_branch = None
            pooling = "mean"

        with pytest.raises(ValueError, match="cv must be"):
            cross_validate(
                FakeModel(),
                self.systems,
                label_key="energy",
                cv=1,
                group_by="formula",
            )


class TestStandardScalerConsistency:
    def test_same_predictions_on_same_data(self):
        from sklearn.linear_model import (
            Ridge,
        )
        from sklearn.pipeline import (
            make_pipeline,
        )
        from sklearn.preprocessing import (
            StandardScaler,
        )

        from dpa_adapt.cv import (
            _build_sklearn_head,
        )

        rng = np.random.default_rng(42)
        X = rng.normal(size=(100, 32))
        y = rng.normal(size=(100,))

        head1 = make_pipeline(StandardScaler(), _build_sklearn_head("ridge", seed=42))
        head1.fit(X, y)
        pred1 = head1.predict(X)

        head2 = make_pipeline(StandardScaler(), Ridge(alpha=1.0, random_state=42))
        head2.fit(X, y)
        pred2 = head2.predict(X)

        np.testing.assert_array_almost_equal(pred1, pred2)


@pytest.fixture
def fold_model(monkeypatch):
    from types import (
        SimpleNamespace,
    )

    monkeypatch.setattr(
        "dpa_adapt.data.desc_cache.get_per_system_descriptor",
        lambda system, **kwargs: system.features,
    )
    return SimpleNamespace(pretrained="model", model_branch=None, pooling="mean")


class TestDeterministicCV:
    """Ensures cross_validate with frozen_sklearn + GroupKFold is deterministic."""

    def test_deterministic_folds_same_result_twice(self, tmp_path, monkeypatch):
        raise pytest.skip("needs real DPA checkpoint to extract descriptors")

    @pytest.mark.parametrize(
        ("granularity", "expected"), [("frame", [6, 3, 0]), ("composition", [3, 3, 0])]
    )
    @pytest.mark.parametrize("label_key", ["energy", "bandgap"])
    def test_manifest_folds(
        self, tmp_path, monkeypatch, granularity, expected, fold_model, label_key
    ):
        systems = _write_oer_tree(str(tmp_path), ["A", "B", "C", "D"], nsets=2)
        manifest = _make_manifest([["A"], ["B"], ["C"]], test=["D"])
        for system, value in zip(systems, [0, 2, 4, 0, 12, 2, 4, 0], strict=True):
            system.features = np.arange(6).reshape(3, 2)
            system.data["energies"] = np.full(3, value)
            np.save(
                Path(system._dpa_source) / "set.000" / "bandgap.npy",
                system.data["energies"],
            )
        cached = []
        monkeypatch.setattr(
            "dpa_adapt.finetuner.ensure_per_system_cache",
            lambda selected, **kwargs: cached.extend(selected),
        )
        model = fold_model
        result = cross_validate(
            model,
            systems,
            label_key=label_key,
            manifest=manifest,
            min_groups_warn=4,
            granularity=granularity,
        )
        assert sorted(_formula_to_group(cached)) == ["A", "A", "B", "B", "C", "C"]
        assert result["n_independent"] == 3
        assert any("Only 3 independent" in warning for warning in result["warnings"])
        np.testing.assert_allclose(result["test_mae"], expected, atol=1e-12)

        for system in systems:
            system.data["forces"] = np.zeros((3, 10, 3))
        with pytest.raises(ValueError, match="one scalar per frame"):
            cross_validate(
                model,
                systems,
                label_key="force",
                manifest=manifest,
                granularity=granularity,
            )


@pytest.mark.parametrize("sizes", [(4,), (3, 1)])
def test_composition_pooling_weights_frames(fold_model, sizes):
    from types import (
        SimpleNamespace,
    )

    from dpa_adapt.cv import (
        _fold_reader,
    )

    labels = np.array([0, 0, 0, 12])
    descriptors = np.array([[1, 2], [2, 3], [3, 4], [10, 15]])
    systems = []
    start = 0
    for size in sizes:
        rows = slice(start, start + size)
        systems.append(
            SimpleNamespace(data={"energies": labels[rows]}, features=descriptors[rows])
        )
        start += size
    model = fold_model
    read = _fold_reader(systems, ["A"] * len(systems), "energy", "composition", model)
    features, targets = read({"A"})
    np.testing.assert_allclose(features, [[4, 6]])
    np.testing.assert_allclose(targets, [3])


def test_half_precision_labels(tmp_path, monkeypatch, fold_model):
    from dpa_adapt.cv import (
        _fold_reader,
    )

    systems = _write_oer_tree(str(tmp_path), ["A", "B"], nsets=1)
    for system in systems:
        system.features = np.ones((128, 2))
        system.data["energies"] = np.tile(
            np.array([-1024, -1104], dtype=np.float16), 64
        )
    monkeypatch.setattr(
        "dpa_adapt.finetuner.ensure_per_system_cache", lambda *args, **kwargs: None
    )
    result = cross_validate(
        fold_model,
        systems,
        label_key="energy",
        manifest=_make_manifest([["A"], ["B"]], test=[]),
        granularity="frame",
    )
    np.testing.assert_allclose(result["test_r2"], [0, 0])
    np.testing.assert_allclose(result["test_mae"], [40, 40])
    read = _fold_reader(systems, ["A", "B"], "energy", "composition", fold_model)
    _, targets = read({"A"})
    np.testing.assert_array_equal(targets, [-1064])


@pytest.mark.parametrize("sizes", [(2, 4), (3, None)])
def test_sidecar_matches_each_coordinate_set(tmp_path, fold_model, sizes):
    from types import (
        SimpleNamespace,
    )

    from dpa_adapt.cv import (
        _fold_reader,
    )
    from dpa_adapt.data.loader import (
        _SOURCE_ATTR,
    )
    from dpa_adapt.finetuner import (
        DPADataError,
    )

    for idx, size in enumerate(sizes):
        folder = tmp_path / f"set.{idx:03d}"
        folder.mkdir()
        np.save(folder / "coord.npy", np.zeros((3, 6)))
        if size is not None:
            np.save(folder / "bandgap.npy", np.arange(size))
    system = SimpleNamespace(data={}, features=np.ones((6, 2)))
    setattr(system, _SOURCE_ATTR, str(tmp_path))
    read = _fold_reader([system], ["A"], "bandgap", "frame", fold_model)
    with pytest.raises(DPADataError, match=r"bandgap\.npy"):
        read({"A"})


@pytest.mark.parametrize("key", ["energy", "energies"])
@pytest.mark.parametrize("fmt", [None, "deepmd/npy", "deepmd/comp", "DEEPMD/NPY"])
def test_standard_energy_matches_each_set(tmp_path, key, fmt):
    from shutil import (
        copytree,
    )

    from dpa_adapt.data.errors import (
        DPADataError,
    )
    from dpa_adapt.finetuner import (
        _load_labels,
    )

    _write_system(str(tmp_path))
    first = tmp_path / "set.000"
    second = copytree(first, tmp_path / "set.001")
    assert _load_labels(load_data(tmp_path, fmt=fmt), key).size == 6
    for folder, size in [(first, 2), (second, 4)]:
        np.save(folder / "energy.npy", np.ones((size, 1)))
    with pytest.raises(DPADataError, match=r"energy\.npy"):
        load_data(tmp_path, fmt=fmt)
