# SPDX-License-Identifier: LGPL-3.0-or-later
import os
import tempfile
import unittest
from pathlib import (
    Path,
)

import numpy as np
import pytest

from deepmd.atomistic.charge_state import (
    validate_charge_states,
)
from deepmd.data.reading.fields import (
    DataRequirementItem,
)
from deepmd.train.sampling.delivery.batch import (
    normalize_batch,
    split_batch,
)
from deepmd.train.sampling.delivery.fields import (
    condition_fields,
)
from deepmd.train.sampling.lmdb.stream import (
    LmdbDataSystem,
)
from deepmd.train.sampling.npy.stream import (
    DeepmdData,
)
from tests.cases.sources.lmdb import (
    training_array,
    training_frame,
    write_lmdb,
    write_training_lmdb,
)

UNADDRESSABLE_STATES = (
    ([], "complete"),
    ([1.0], "complete"),
    ([True, 2], "integers"),
    (["0", "1"], "integers"),
    (np.array([0, 1], dtype="timedelta64[D]"), "integers"),
    (np.array([[1 + 2j, 2]]), "integers"),
    ([[np.nan, 1.0]], "charge must be an integer"),
    ([[0.0, np.inf]], "multiplicity must be an integer"),
    ([[0.5, 1.0]], "charge must be an integer"),
    ([[0.0, 1.5]], "multiplicity must be an integer"),
    ([[-101.0, 1.0]], r"charge must lie in \[-100, 100\)"),
    ([[100.0, 1.0]], r"charge must lie in \[-100, 100\)"),
    ([[0.0, -1.0]], r"multiplicity must lie in \[0, 100\)"),
    ([[0.0, 100.0]], r"multiplicity must lie in \[0, 100\)"),
)


@pytest.mark.cpu_ci
@pytest.mark.usefixtures("preserve_data_rng")
class TestNormalizeBatchChargeState(unittest.TestCase):
    """Only available charge conditions reach the model."""

    @staticmethod
    def _batch(charge_spin: list[list[float]], nframes: int = 1) -> dict:
        return {
            "coord": np.zeros((nframes, 2, 3)),
            "type": np.zeros((nframes, 2), dtype=int),
            "charge_spin": np.asarray(charge_spin, dtype=np.float64),
            "find_charge_spin": 1.0,
        }

    def test_unaddressable_states_are_rejected(self) -> None:
        for state, message in UNADDRESSABLE_STATES:
            with self.subTest(charge_spin=state):
                with self.assertRaisesRegex(ValueError, message):
                    validate_charge_states(state)

    def test_every_frame_is_checked(self) -> None:
        # A valid first frame must not mask an invalid later one.
        with self.assertRaisesRegex(ValueError, "charge must be an integer"):
            normalize_batch(self._batch([[0.0, 1.0], [0.5, 1.0]], nframes=2))

    def test_addressable_states_pass_through_unchanged(self) -> None:
        batch = normalize_batch(self._batch([[-1.0, 3.0], [2.0, 0.0]], nframes=2))
        inputs, _ = split_batch(batch)
        np.testing.assert_array_equal(inputs["charge_spin"], [[-1.0, 3.0], [2.0, 0.0]])

    def test_frame_axis_precedes_the_condition_axis(self) -> None:
        batch = self._batch([[0, 1], [1, 2], [0, 3]], nframes=3)
        states = batch["charge_spin"]
        batch["charge_spin"] = states.ravel()
        np.testing.assert_array_equal(normalize_batch(batch)["charge_spin"], states)
        for invalid in (states.T, states[:1]):
            batch["charge_spin"] = invalid
            with self.assertRaisesRegex(ValueError, "charge_spin"):
                normalize_batch(batch)

    def test_an_unclaimed_condition_is_left_alone(self) -> None:
        # ``find_charge_spin`` false means the frame carries a placeholder the
        # model never reads, so it is not a state and is not checked.
        batch = dict(self._batch([[0.5, 1.0]]), find_charge_spin=0.0)
        normalized = normalize_batch(batch)
        self.assertIs(normalized["charge_spin"], batch["charge_spin"])
        inputs, _ = split_batch(normalized)
        self.assertNotIn("charge_spin", inputs)

    def test_a_batch_without_a_condition_is_left_alone(self) -> None:
        batch = self._batch([[0.0, 1.0]])
        del batch["charge_spin"], batch["find_charge_spin"]
        self.assertNotIn("charge_spin", normalize_batch(batch))


@pytest.mark.cpu_ci
@pytest.mark.usefixtures("preserve_data_rng")
class TestStandardDatasetChargeState(unittest.TestCase):
    """A condition read from a standard system reaches the same guard."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name)
        set_dir = self.root / "set.000"
        set_dir.mkdir()
        atom_types = np.array([0, 1], dtype=np.int32)
        np.savetxt(self.root / "type.raw", atom_types, fmt="%d")
        np.save(set_dir / "coord.npy", np.zeros((1, atom_types.size * 3)))
        np.save(set_dir / "box.npy", np.eye(3).reshape(1, 9))
        self.set_dir = set_dir

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def _batch(self, charge_spin: list[float]) -> dict:
        np.save(self.set_dir / "charge_spin.npy", np.asarray([charge_spin]))
        data = DeepmdData(str(self.root))
        data.add_data_requirements(
            condition_fields(
                dim_fparam=0, dim_aparam=0, has_charge_spin=True, has_spin=False
            )
        )
        return data.get_batch(1)

    def test_an_unaddressable_state_is_rejected(self) -> None:
        fractional = np.nextafter(np.longdouble(1), np.longdouble(2))
        with self.assertRaisesRegex(ValueError, "charge must be an integer"):
            normalize_batch(self._batch([fractional, 1.0]))

    def test_condition_dtype_is_checked_before_conversion(self) -> None:
        with self.assertRaisesRegex(ValueError, "real integers"):
            self._batch([False, True])

    def test_an_addressable_state_survives(self) -> None:
        batch = normalize_batch(self._batch([-1.0, 3.0]))
        np.testing.assert_allclose(
            np.reshape(batch["charge_spin"], (-1, 2)), [[-1.0, 3.0]]
        )


@pytest.mark.cpu_ci
class TestLmdbTrainingData(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = self.enterContext(tempfile.TemporaryDirectory())
        self.lmdb_path = os.path.join(self.tmpdir, "test.lmdb")

    def _charge_data(self, charge_spin: np.ndarray) -> LmdbDataSystem:
        path = os.path.join(self.tmpdir, f"charge-{charge_spin[0, 0]}.lmdb")
        frame = training_frame(6, 0)
        frame["charge_spin"] = training_array(charge_spin)
        metadata = {
            "nframes": 1,
            "frame_idx_fmt": "012d",
            "system_info": {"formula": "O3H3", "natoms": [3, 3], "nframes": 1},
        }
        write_lmdb(path, metadata, [frame])
        data = LmdbDataSystem(path, ["O", "H"], batch_size=1, seed=0)
        self.addCleanup(data.close)
        data.add_data_requirements(
            condition_fields(
                dim_fparam=0, dim_aparam=0, has_charge_spin=True, has_spin=False
            )
        )
        data.add_data_requirements([DataRequirementItem("force", 3, atomic=True)])
        return data

    def test_unaddressable_charge_state_is_rejected(self) -> None:
        """A stored condition must index a valid row before model execution."""
        fractional = np.nextafter(np.longdouble(1), np.longdouble(2))
        for state, message in (
            (np.array([[False, True]]), "real integers"),
            (np.array([[1j, 1.0]]), "real integers"),
            (np.array([[fractional, 1.0]]), "charge must be an integer"),
            (np.array([[0.0, 100.0]]), r"multiplicity must lie in \[0, 100\)"),
        ):
            with self.subTest(charge_spin=state.tolist()):
                ds = self._charge_data(state)
                with self.assertRaisesRegex(ValueError, message):
                    normalize_batch(ds.get_batch())

    def test_addressable_charge_state_survives_the_batch(self) -> None:
        ds = self._charge_data(np.array([[-1.0, 3.0]]))
        inputs, labels = split_batch(normalize_batch(ds.get_batch()))
        assert "atype" in inputs and "coord" in inputs
        assert "natoms" in labels and "force" in labels
        np.testing.assert_allclose(
            np.reshape(inputs["charge_spin"], (-1, 2)), [[-1.0, 3.0]]
        )

    def test_missing_mandatory_model_input_is_rejected(self) -> None:
        """A required model input cannot silently become a zero-filled batch."""
        write_training_lmdb(self.lmdb_path, nframes=8, natoms=6)
        ds = LmdbDataSystem(
            lmdb_path=self.lmdb_path,
            type_map=["O", "H"],
            batch_size=2,
            seed=0,
            num_workers=0,
        )
        ds.add_data_requirements(
            [DataRequirementItem("spin", 3, atomic=True, must=True)]
        )
        try:
            with self.assertRaisesRegex(
                RuntimeError,
                r"spin.*frame \d+.*test\.lmdb.*field is absent",
            ):
                ds.get_batch()
        finally:
            ds.close()
