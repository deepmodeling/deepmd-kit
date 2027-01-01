# SPDX-License-Identifier: LGPL-3.0-or-later
"""Study groups, scaling and held-out errors for fixed representations."""

import json
import os
import shutil
from pathlib import (
    Path,
)

import numpy as np
import pytest

from dpa_adapt import (
    DPARegressor,
    cross_validate,
    extract_descriptors,
    train_test_split,
)
from dpa_adapt.data.systems import (
    load_data,
)
from tests.integration.dpa_adapt.fixtures.pretrained import pretrained as pretrained
from tests.integration.dpa_adapt.fixtures.systems import (
    write_system,
)

pytestmark = pytest.mark.cpu_ci


def test_repeated_sources(tmp_path: Path) -> None:
    roots = [write_system(tmp_path / name) for name in ("a", "b", "c")]
    alias = tmp_path / "alias"
    alias.symlink_to(roots[0], target_is_directory=True)
    linked = shutil.copytree(roots[0], tmp_path / "linked", copy_function=os.link)
    systems = load_data([*roots, alias, linked])
    train, valid, test = train_test_split(systems)
    assert sorted(map(len, (train, valid, test))) == [1, 1, 3]
    assert [systems[0], *systems[-2:]] in (train, valid, test)
    with pytest.raises(ValueError, match="conflicting groups"):
        train_test_split(systems, group_by=list("abcab"))
    for repeated in (alias, linked):
        with pytest.raises(ValueError, match="conflicting groups"):
            train_test_split([*roots, repeated], group_by=list("abcd"))
    with pytest.raises(ValueError, match="no training groups"):
        train_test_split(systems[:2])
    for key in ("test_size", "valid_size"):
        with pytest.raises(ValueError, match=key):
            train_test_split(systems, **{key: float("nan")})


def test_manifest_split(tmp_path: Path) -> None:
    systems = [write_system(tmp_path / name) for name in ("a", "b", "c")]
    manifest = tmp_path / "split.json"
    for spec, error in (
        ({"parts": [["A"], ["B"]], "test": ["A"]}, "multiple splits"),
        ({"parts": [["A"], []], "test": ["B", "C"]}, "nonempty"),
        ({"parts": [["A"], ["B"]]}, "coverage"),
        ({"parts": [["A"], ["B"]], "test": ["C", "missing"]}, "coverage"),
    ):
        manifest.write_text(json.dumps(spec))
        with pytest.raises(ValueError, match=error):
            train_test_split(systems, group_by=list("ABC"), manifest=manifest)
    manifest.write_text(json.dumps({"parts": [["A"], ["B"]], "test": ["C"]}))
    assert train_test_split(systems, group_by=list("ABC"), manifest=manifest) == tuple(
        [source] for source in systems
    )


@pytest.mark.parametrize("method", ["ridge", "rf", "mlp"])
def test_training_fold_scaling(pretrained: str, tmp_path: Path, method: str) -> None:
    """Fit an independent transform to the pooled training frames of each fold."""
    from sklearn.preprocessing import (
        StandardScaler,
    )

    from dpa_adapt.regression.estimators import (
        build_regressor,
    )

    names = ["A", "B", "C", "D", "E"]
    contexts = np.array([1.0, 2.0, 5.0, 50.0, 300.0])
    targets = np.arange(len(names), dtype=float)
    roots = [
        write_system(
            tmp_path / name, nframes=1, energy=np.array([value]), fparam=np.array([[x]])
        )
        for name, x, value in zip(names, contexts, targets, strict=True)
    ]
    model = DPARegressor(pretrained, "selected", predictor=method, fparam_dim=1, seed=5)
    report = cross_validate(model, roots, group_by=names, cv=2, split_seed=7)
    folds = report["validation_groups"]
    assert list(map(len, folds)) == [3, 2] and set.union(*map(set, folds)) == set(names)
    scores = report["scores"]["energy"]
    assert scores["aggregate"]["r2_folds"] == 2
    features = np.column_stack(
        (extract_descriptors(roots, pretrained, "selected"), contexts)
    )
    residuals = []
    for i, group in enumerate(folds):
        valid = np.isin(names, group)
        pipe = build_regressor(method, 5)
        scaled = StandardScaler().fit(features[~valid]).transform(features)
        estimator = pipe[-1].fit(scaled[~valid], targets[~valid])
        diff = estimator.predict(scaled[valid]) - targets[valid]
        residuals.extend(diff)
        assert scores["test_mae"][i] == pytest.approx(np.mean(np.abs(diff)))
        assert scores["test_r2"][i] == pytest.approx(
            1 - np.mean(diff**2) / np.var(targets[valid])
        )
    assert scores["pooled"]["mae"] == pytest.approx(np.mean(np.abs(residuals)))


@pytest.mark.parametrize("sizes", [(4,), (3, 1)])
def test_group_weighting(
    pretrained: str, tmp_path: Path, sizes: tuple[int, ...]
) -> None:
    """A group spanning several sources is weighted by its eligible frame count."""
    labels = np.array([0.0, 0.0, 0.0, 12.0])
    paths = []
    start = 0
    for i, size in enumerate(sizes):
        paths.append(
            write_system(
                tmp_path / f"a-{i}", nframes=size, gap=labels[start : start + size]
            )
        )
        start += size
    paths.append(
        write_system(
            tmp_path / "b",
            nframes=2,
            gap=np.array([0.0, np.nan]),
            frame_mask=np.array([1, 0]),
        )
    )
    # No labels are needed for the held-out groups.
    paths.append(write_system(tmp_path / "test"))
    manifest = tmp_path / "split.json"
    manifest.write_text(json.dumps({"parts": [["A"], ["B"]], "test": ["T"]}))
    report = cross_validate(
        DPARegressor(pretrained, "selected", predictor="ridge"),
        paths,
        label_key="gap",
        group_by=["A"] * len(sizes) + ["B", "T"],
        granularity="group",
        manifest=manifest,
    )
    assert report["n_groups"] == 2
    scores = report["scores"]["gap"]
    np.testing.assert_allclose(scores["test_mae"], [3.0, 3.0])
    assert scores["aggregate"]["r2_folds"] == 0
    assert scores["pooled"]["r2"] == -3


def test_holdout_rows(
    pretrained: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only retained rows supply regression inputs, observations and masks."""
    monkeypatch.setenv("DP_TEST_CHUNK_ATOMS", "4")
    path = write_system(
        tmp_path / "data",
        nframes=4,
        gap=np.array([1.0, np.nan, 4.0, 10.0]),
        fparam=np.array([[0.0], [np.nan], [2.0], [3.0]]),
        frame_mask=np.array([1, 1, 1, 0]),
    )
    (path / "dpa_adapt.json").write_text(json.dumps({"groups": ["A", "T", "B", "A"]}))
    manifest = tmp_path / "split.json"
    manifest.write_text(json.dumps({"parts": [["A"], ["B"]], "test": ["T"]}))
    report = cross_validate(
        DPARegressor(pretrained, "selected", predictor="ridge", fparam_dim=1),
        [path, path],
        label_key="gap",
        manifest=manifest,
    )
    scores = report["scores"]["gap"]
    np.testing.assert_array_equal(scores["n_valid"], [2, 2])
    np.testing.assert_allclose(scores["test_mae"], [3.0, 3.0])


def test_holdout_and_missing_targets(pretrained: str, tmp_path: Path) -> None:
    values = np.tile(np.array([-1024, -1104], dtype=np.float16), 4)
    paths = [
        write_system(tmp_path / name, nframes=len(values), energy=values)
        for name in ("a", "b")
    ]
    model = DPARegressor(pretrained, "selected", predictor="ridge")
    scores = cross_validate(model, paths, cv="holdout")
    assert len(scores["validation_groups"]) == 1
    with pytest.raises(ValueError, match="at least"):
        cross_validate(model, paths, cv=3)
    with pytest.raises(ValueError, match="granularity"):
        cross_validate(model, paths, cv=2, granularity="unknown")
    with pytest.raises(ValueError, match="eligible"):
        cross_validate(model, paths, cv=2, label_key="gap")


def test_partial_validation_targets(pretrained: str, tmp_path: Path) -> None:
    """A missing label excludes that target alone from frame validation."""
    values = np.zeros(3)
    a = write_system(tmp_path / "a", energy=values, gap=values)
    b = write_system(tmp_path / "b", energy=values, gap=values)
    extra = write_system(
        tmp_path / "extra",
        energy=np.array([12.0, 96.0, 24.0]),
        frame_mask=np.array([1, 0, 1]),
    )
    masked = write_system(tmp_path / "masked", energy=values, frame_mask=values)
    model = DPARegressor(pretrained, "selected", predictor="ridge")
    report = cross_validate(
        model,
        [a, b, extra, masked],
        label_key=["energy", "gap"],
        group_by=list("ABAC"),
        cv=3,
    )
    scores = report["scores"]
    fold = report["validation_groups"].index(["A"])
    assert scores["energy"]["n_valid"][fold] == 5
    empty = report["validation_groups"].index(["C"])
    assert scores["gap"]["n_valid"][fold] == 3
    for result in scores.values():
        assert result["n_valid"][empty] == 0
        assert np.isnan(result["test_mae"][empty])
        assert result["aggregate"]["mae_folds"] == 2
    assert scores["energy"]["test_mae"][fold] == pytest.approx(36 / 5)
    assert scores["energy"]["pooled"]["mae"] == pytest.approx(36 / 8)
    assert scores["gap"]["pooled"]["mae"] == 0
