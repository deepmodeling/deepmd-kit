# SPDX-License-Identifier: LGPL-3.0-or-later
"""Frame context is scaled on the training population and retained for prediction."""

from pathlib import (
    Path,
)

import numpy as np
import pytest

from dpa_adapt import (
    DPAConditionError,
    DPARegressor,
    FittedRegressor,
)
from tests.integration.dpa_adapt.fixtures.pretrained import pretrained as pretrained
from tests.integration.dpa_adapt.fixtures.pretrained import systems_npy as systems_npy

pytestmark = pytest.mark.cpu_ci


def test_prediction_conditions(
    systems_npy: list[str], tmp_path: Path, pretrained: str
) -> None:
    system = systems_npy[0]
    folder = Path(system) / "set.000"
    unconditioned = DPARegressor(pretrained, "selected", predictor="ridge").fit(
        system, target_key="energy"
    )
    original = unconditioned.predict(system).predictions
    np.save(folder / "fparam.npy", [[0.0], [1.0]])
    np.testing.assert_array_equal(unconditioned.predict(system).predictions, original)

    tuner = DPARegressor(pretrained, "selected", predictor="ridge", fparam_dim=1).fit(
        system, target_key="energy"
    )
    assert (
        tuner.members[0].n_features_in_ == unconditioned.members[0].n_features_in_ + 1
    )
    predictor = FittedRegressor.load(tuner.save(str(tmp_path / "predictor.pth")))
    reference = tuner.predict(system).predictions
    np.testing.assert_allclose(predictor.predict(system).predictions, reference)
    np.save(folder / "fparam.npy", [[1.0], [0.0]])
    assert not np.allclose(predictor.predict(system).predictions, reference)
    with pytest.raises(DPAConditionError, match="fit with fparam"):
        predictor.predict(systems_npy[1])
    np.save(folder / "fparam.npy", [[1.0], [np.nan]])
    with pytest.raises(DPAConditionError, match=r"finite.*fparam\.npy"):
        predictor.predict(system)


def test_condition_column_cannot_be_supervised_target(
    systems_npy: list[str],
    pretrained: str,
) -> None:
    """Reject fitting or configuring a property target that overlaps a condition."""
    from dpa_adapt import (
        DPATrainer,
        MFTFineTuner,
        cross_validate,
    )
    from dpa_adapt.data.systems import (
        load_data,
    )

    for system in systems_npy:
        folder = Path(system) / "set.000"
        count = len(np.load(folder / "coord.npy"))
        np.save(folder / "fparam.npy", np.arange(count, dtype=float)[:, None])

    tuner = DPARegressor(pretrained, "selected", predictor="ridge", fparam_dim=1)
    for target in ("fparam", "find_fparam", ["energy", "fparam"]):
        with pytest.raises(ValueError, match="condition label"):
            tuner.fit(systems_npy, target_key=target)
    with pytest.raises(ValueError, match="condition label"):
        cross_validate(
            tuner, load_data(systems_npy), label_key="fparam", group_by=None, cv=2
        )

    for reserved in ("fparam", "aparam", "charge_spin", "spin", "coord", "find_coord"):
        with pytest.raises(ValueError, match="reserved"):
            DPATrainer(
                train_systems=systems_npy,
                valid_systems=systems_npy,
                type_map=["O", "H"],
                property_name=reserved,
            )
        with pytest.raises(ValueError, match="reserved"):
            MFTFineTuner("model.pt", property_name=reserved)

    root = Path(systems_npy[0])
    (root / "set.000/leak.npy").hardlink_to(root / "set.000/fparam.npy")
    with pytest.raises(ValueError, match="aliases condition"):
        tuner.fit(root, target_key="leak")
    with pytest.raises(ValueError, match="aliases condition"):
        DPATrainer(
            train_systems=systems_npy,
            valid_systems=systems_npy,
            type_map=["O", "H"],
            property_name="leak",
            fparam_dim=1,
            max_steps=1,
        ).fit()
    mapped = np.load(root / "set.000/fparam.npy", mmap_mode="r")
    with pytest.raises(ValueError, match="aliases condition"):
        tuner.fit(root, labels=mapped[:, 0])

    # The dpdata alias refers to energy.npy unless a literal column exists.
    folder = root / "set.000"
    (folder / "energy.npy").unlink()
    (folder / "energy.npy").hardlink_to(folder / "fparam.npy")
    loaded = load_data(root)
    with pytest.raises(ValueError, match="aliases condition"):
        tuner.fit(loaded, target_key="energies")
    literal = np.arange(len(loaded[0])) + 10
    np.save(folder / "energies.npy", literal)
    fit = tuner.fit(loaded, target_key="energies")
    np.testing.assert_array_equal(fit.evaluate(loaded).labels.ravel(), literal)

    # Literal "type" remains an accepted neural property target.
    trainer = DPATrainer(
        train_systems=systems_npy,
        valid_systems=systems_npy,
        type_map=["O", "H"],
        property_name="type",
    )
    assert trainer.property_name == "type"
