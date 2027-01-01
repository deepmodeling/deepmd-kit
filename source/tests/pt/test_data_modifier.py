# SPDX-License-Identifier: LGPL-3.0-or-later
"""Test data modification functionality.

This module tests the data modification functionality, specifically
testing the BaseModifier implementations and their effects on training and
validation data. It includes:

1. Test modifier implementations (random_tester and zero_tester)
2. Tests to verify data modification is applied correctly
3. Tests to ensure data modification is only applied once

The tests use parameterized testing with different batch sizes for training
and validation data.
"""

import json
import os
import shutil
import tempfile
import unittest
from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch
from dargs import (
    Argument,
)

from deepmd.data.reader import (
    DeepmdData,
)
from deepmd.dpmodel.array_api import (
    Array,
)
from deepmd.infer import (
    DeepEval,
)
from deepmd.pt.entrypoints.main import (
    freeze,
    get_trainer,
)
from deepmd.pt.modifier.base_modifier import (
    BaseModifier,
)
from deepmd.pt.utils import (
    env,
)
from deepmd.pt.utils.utils import (
    to_numpy_array,
)
from deepmd.utils.argcheck import (
    modifier_args_plugin,
)

from ..consistent.common import (
    parameterized_cases,
)

doc_random_tester = "A test modifier that multiplies energy, force, and virial data by a deterministic random factor."
doc_zero_tester = "A test modifier that zeros out energy, force, and virial data by subtracting their original values."
doc_scaling_tester = "A test modifier that applies scaled model predictions as data modification using a frozen model."


@modifier_args_plugin.register("random_tester", doc=doc_random_tester)
def modifier_random_tester() -> list[Argument]:
    doc_seed = "Random seed used to initialize the random number generator for deterministic scaling factors."
    doc_use_cache = "Whether to cache modified frames to improve performance by avoiding recomputation."
    return [
        Argument("seed", int, optional=True, doc=doc_seed),
        Argument("use_cache", bool, optional=True, doc=doc_use_cache),
    ]


@modifier_args_plugin.register("zero_tester", doc=doc_zero_tester)
def modifier_zero_tester() -> list[Argument]:
    doc_use_cache = "Whether to cache modified frames to improve performance by avoiding recomputation."
    return [
        Argument("use_cache", bool, optional=True, doc=doc_use_cache),
    ]


@modifier_args_plugin.register("scaling_tester", doc=doc_scaling_tester)
def modifier_scaling_tester() -> list[Argument]:
    doc_model_name = "The name of the frozen energy model file."
    doc_sfactor = "The scaling factor for correction."
    doc_use_cache = "Whether to cache modified frames to improve performance by avoiding recomputation."
    return [
        Argument("model_name", str, optional=False, doc=doc_model_name),
        Argument("sfactor", float, optional=False, doc=doc_sfactor),
        Argument("use_cache", bool, optional=True, doc=doc_use_cache),
    ]


@BaseModifier.register("random_tester")
class ModifierRandomTester(BaseModifier):
    def __new__(cls, *args, **kwargs):
        return super().__new__(cls)

    def __init__(
        self,
        seed: int = 1,
        use_cache: bool = True,
    ) -> None:
        """Construct a random_tester modifier that scales data by deterministic random factors for testing."""
        super().__init__(use_cache)
        self.modifier_type = "random_tester"
        # Use a fixed seed for deterministic behavior
        self.rng = np.random.default_rng(seed)
        self.sfactor = self.rng.random()

    def forward(
        self,
        coord: torch.Tensor,
        atype: torch.Tensor,
        box: torch.Tensor | None = None,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        do_atomic_virial: bool = False,
        charge_spin: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Implementation of abstractmethod."""
        return {}

    def modify_data(self, data: dict[str, Array | float], data_sys: DeepmdData) -> None:
        """Multiply by a deterministic factor for testing."""
        if (
            "find_energy" not in data
            and "find_force" not in data
            and "find_virial" not in data
        ):
            return

        if "find_energy" in data and data["find_energy"] == 1.0:
            data["energy"] = data["energy"] * self.sfactor
        if "find_force" in data and data["find_force"] == 1.0:
            data["force"] = data["force"] * self.sfactor
        if "find_virial" in data and data["find_virial"] == 1.0:
            data["virial"] = data["virial"] * self.sfactor


@BaseModifier.register("zero_tester")
class ModifierZeroTester(BaseModifier):
    def __new__(cls, *args, **kwargs):
        return super().__new__(cls)

    def __init__(
        self,
        use_cache: bool = True,
    ) -> None:
        """Construct a modifier that zeros out data for testing."""
        super().__init__(use_cache)
        self.modifier_type = "zero_tester"

    def forward(
        self,
        coord: torch.Tensor,
        atype: torch.Tensor,
        box: torch.Tensor | None = None,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        do_atomic_virial: bool = False,
        charge_spin: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Implementation of abstractmethod."""
        return {}

    def modify_data(self, data: dict[str, Array | float], data_sys: DeepmdData) -> None:
        """Zero out energy, force, and virial data."""
        if (
            "find_energy" not in data
            and "find_force" not in data
            and "find_virial" not in data
        ):
            return

        if "find_energy" in data and data["find_energy"] == 1.0:
            data["energy"] -= data["energy"]
        if "find_force" in data and data["find_force"] == 1.0:
            data["force"] -= data["force"]
        if "find_virial" in data and data["find_virial"] == 1.0:
            data["virial"] -= data["virial"]


@BaseModifier.register("scaling_tester")
class ModifierScalingTester(BaseModifier):
    def __new__(cls, *args, **kwargs):
        return super().__new__(cls)

    def __init__(
        self,
        model_name: str,
        sfactor: float = 1.0,
        use_cache: bool = True,
    ) -> None:
        """Initialize a test modifier that applies scaled model predictions using a frozen model."""
        super().__init__(use_cache)
        self.modifier_type = "scaling_tester"
        self.model_name = model_name
        self.sfactor = sfactor
        self.model = torch.jit.load(model_name, map_location=env.DEVICE)

    def forward(
        self,
        coord: torch.Tensor,
        atype: torch.Tensor,
        box: torch.Tensor | None = None,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        do_atomic_virial: bool = False,
        charge_spin: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Take scaled model prediction as data modification."""
        model_pred = self.model(
            coord=coord,
            atype=atype,
            box=box,
            do_atomic_virial=do_atomic_virial,
            fparam=fparam,
            aparam=aparam,
        )
        if isinstance(model_pred, tuple):
            model_pred = model_pred[0]
        for k in ["energy", "force", "virial"]:
            model_pred[k] = model_pred[k] * self.sfactor
        return model_pred


@pytest.fixture(scope="module")
def modifier_reference_path(tmp_path_factory) -> Path:
    """Share only the unmodified frozen reference, never a mutable trainer."""
    return tmp_path_factory.mktemp("modifier_reference") / "reference.pth"


# Both cache modes see single-frame and batched data on each side.
@parameterized_cases(
    (1, 1, False),
    (2, 2, False),
    (1, 2, True),
    (2, 1, True),
)
class TestDataModifier(unittest.TestCase):
    @pytest.fixture
    def _modifier_reference(self, modifier_reference_path) -> None:
        self.modifier_reference_path = modifier_reference_path

    def setUp(self) -> None:
        """Set up test fixtures."""
        input_json = str(Path(__file__).parent / "water/se_e2_a.json")
        # Four distinct frames per system exercise both batch sizes, cache
        # reuse, and multiple systems without modifying all 240 source frames
        # before every test. Keep the real coordinates, forces, and atom types.
        data_dir = tempfile.TemporaryDirectory(prefix="pt_modifier_data_")
        self.addCleanup(data_dir.cleanup)
        if not hasattr(self, "modifier_reference_path"):
            # unittest does not inject pytest fixtures. Keep standalone runs
            # independent, while pytest shares its immutable module reference.
            self.modifier_reference_path = Path(data_dir.name) / "reference.pth"
        training_data = []
        for name in ("data_0", "data_1"):
            source = Path(__file__).parent / "water/data" / name
            target = Path(data_dir.name) / name
            (target / "set.000").mkdir(parents=True)
            for filename in ("type.raw", "type_map.raw"):
                shutil.copyfile(source / filename, target / filename)
            for array in (source / "set.000").glob("*.npy"):
                np.save(target / "set.000" / array.name, np.load(array)[:4])
            training_data.append(str(target))
        validation_data = [training_data[1]]
        with open(input_json, encoding="utf-8") as f:
            config = json.load(f)
        # Modifier correctness is independent of network width. Still train
        # and freeze a real energy/force model for every parameter combination.
        config["model"]["descriptor"]["neuron"] = [8, 16]
        config["model"]["descriptor"]["axis_neuron"] = 4
        config["model"]["fitting_net"]["neuron"] = [16, 16]
        config["model"]["data_stat_nbatch"] = 2
        config["training"]["numb_steps"] = 1
        config["training"]["save_freq"] = 1
        config["learning_rate"]["start_lr"] = 1.0
        config["training"]["training_data"]["systems"] = training_data
        config["training"]["training_data"]["batch_size"] = self.param[0]
        config["training"]["validation_data"]["systems"] = validation_data
        config["training"]["validation_data"]["batch_size"] = self.param[1]
        self.config = config

        self.training_nframes = self.get_dataset_nframes(training_data)
        self.validation_nframes = self.get_dataset_nframes(validation_data)

    def test_init_modify_data(self):
        """Ensure modify_data applied."""
        tmp_config = deepcopy(self.config)
        # add tester data modifier
        tmp_config["model"]["modifier"] = {
            "type": "zero_tester",
            "use_cache": self.param[2],
        }

        # data modification is finished in __init__
        trainer = get_trainer(tmp_config)

        # training data
        training_data = trainer.get_data(is_train=True)
        # validation data
        validation_data = trainer.get_data(is_train=False)

        for dataset in [training_data, validation_data]:
            for kw in ["energy", "force"]:
                data = to_numpy_array(dataset[1][kw])
                np.testing.assert_allclose(data, np.zeros_like(data))

    def test_full_modify_data(self):
        """Ensure modify_data only applied once."""
        tmp_config = deepcopy(self.config)
        # add tester data modifier
        tmp_config["model"]["modifier"] = {
            "type": "random_tester",
            "seed": 1024,
            "use_cache": self.param[2],
        }

        # data modification is finished in __init__
        trainer = get_trainer(tmp_config)

        # training data
        training_data_before = self.get_sampled_data(
            trainer, self.training_nframes, True
        )
        # validation data
        validation_data_before = self.get_sampled_data(
            trainer, self.validation_nframes, False
        )

        trainer.run()

        # training data
        training_data_after = self.get_sampled_data(
            trainer, self.training_nframes, True
        )
        # validation data
        validation_data_after = self.get_sampled_data(
            trainer, self.validation_nframes, False
        )

        for label_kw in ["energy", "force"]:
            self.check_sampled_data(training_data_before, training_data_after, label_kw)
            self.check_sampled_data(
                validation_data_before, validation_data_after, label_kw
            )

    @pytest.mark.usefixtures("_modifier_reference")
    def test_inference(self):
        """Test the inference with data modification by verifying scaled model predictions are properly applied."""
        # The reference is arbitrary trained weights, independent of the
        # modifier's batch/cache matrix. Prepare it once; each case still
        # trains and freezes its own modifier-bearing model below.
        reference_path = str(self.modifier_reference_path)
        if not self.modifier_reference_path.exists():
            trainer = get_trainer(deepcopy(self.config))
            trainer.run()
            freeze("model.ckpt.pt", reference_path)

        tmp_config = deepcopy(self.config)
        sfactor = np.random.default_rng(1).random()
        # add tester data modifier
        tmp_config["model"]["modifier"] = {
            "type": "scaling_tester",
            "model_name": reference_path,
            "sfactor": sfactor,
            "use_cache": self.param[2],
        }

        trainer = get_trainer(tmp_config)
        trainer.run()
        freeze("model.ckpt.pt", "frozen_model.pth")

        cell = np.array(
            [
                5.122106549439247480e00,
                4.016537340154059388e-01,
                6.951654033828678081e-01,
                4.016537340154059388e-01,
                6.112136112297989143e00,
                8.178091365465004481e-01,
                6.951654033828678081e-01,
                8.178091365465004481e-01,
                6.159552512682983760e00,
            ]
        ).reshape(1, 3, 3)
        coord = np.array(
            [
                2.978060152121375648e00,
                3.588469695887098077e00,
                2.792459820604495491e00,
                3.895592322591093115e00,
                2.712091020667753760e00,
                1.366836847133650501e00,
                9.955616170888935690e-01,
                4.121324820711413039e00,
                1.817239061889086571e00,
                3.553661462345699906e00,
                5.313046969500791583e00,
                6.635182659098815883e00,
                6.088601018589653080e00,
                6.575011420004332585e00,
                6.825240650611076099e00,
            ]
        ).reshape(1, -1, 3)
        atype = np.array([0, 0, 0, 1, 1]).reshape(1, -1)

        model = DeepEval("frozen_model.pth")
        modifier = DeepEval(reference_path)
        # model inference without modifier
        model_ref = DeepEval("model.ckpt.pt")

        model_pred = model.eval(coord, cell, atype)
        modifier_pred = modifier.eval(coord, cell, atype)
        model_pred_ref = model_ref.eval(coord, cell, atype)
        # expected: output_model = output_model_ref + sfactor * output_modifier
        for ii in range(3):
            # The compact reference must still make a real correction in all
            # three outputs; otherwise additive parity could pass vacuously.
            self.assertTrue(np.isfinite(modifier_pred[ii]).all())
            self.assertGreater(np.max(np.abs(modifier_pred[ii])), 1e-10)
            expected = model_pred_ref[ii] + sfactor * modifier_pred[ii]
            self.assertFalse(
                np.allclose(model_pred_ref[ii], expected, rtol=1e-5, atol=1e-8),
                "Omitting the modifier must fail the inference tolerance",
            )
            np.testing.assert_allclose(
                model_pred[ii],
                expected,
                rtol=1e-5,
                atol=1e-8,
            )

    def tearDown(self) -> None:
        """Clean up test artifacts after each test.

        Removes model files and other artifacts created during testing.
        """
        for f in os.listdir("."):
            try:
                if f.startswith("frozen_model") and f.endswith(".pth"):
                    os.remove(f)
                elif f.startswith("model") and f.endswith(".pt"):
                    os.remove(f)
                elif f in ["lcurve.out", "checkpoint"]:
                    os.remove(f)
            except OSError:
                # Ignore failures during cleanup to allow remaining files to be processed
                pass

    @staticmethod
    def get_dataset_nframes(dataset: list[str]) -> int:
        """Calculate total number of frames in a dataset.

        Args:
            dataset: List of dataset paths

        Returns
        -------
        int: Total number of frames across all datasets
        """
        nframes = 0
        for _data in dataset:
            _dpdata = DeepmdData(_data)
            nframes += _dpdata.nframes
        return nframes

    @staticmethod
    def get_sampled_data(trainer, nframes: int, is_train: bool):
        """
        Collect all data from trainer and organize by IDs for easy comparison.

        Args:
            trainer: The trainer object
            nframes: Total number of distinct frames across the datasets
            is_train: Whether to get training data (True) or validation data (False)

        Returns
        -------
        dict: A nested dictionary organized by system_id and frame_id
            Format: {system_id: {frame_id: label_dict}}
        """
        output = {}
        # Keep track of all unique frames we've collected
        collected_frames = set()

        # Sampling selects systems randomly. Require every frame, rather than
        # comparing only a possibly empty intersection of two partial passes.
        for _ in range(10 * nframes):
            _, label_dict, log_dict = trainer.get_data(is_train=is_train)

            system_id = log_dict["sid"]
            frame_ids = log_dict["fid"]

            # Initialize system entry if not exists
            if system_id not in output:
                output[system_id] = {}

            # Store label data for each frame ID
            for idx, frame_id in enumerate(frame_ids):
                # Skip if we already have this frame
                frame_key = (system_id, frame_id)
                if frame_key in collected_frames:
                    continue

                # Create a copy of label_dict for this specific frame
                frame_data = {}
                for key, value in label_dict.items():
                    # If value is a tensor/array with batch dimension, extract the specific frame
                    if (
                        hasattr(value, "shape")
                        and len(value.shape) > 0
                        and value.shape[0] == len(frame_ids)
                    ):
                        # Handle batched data - extract the data for this frame
                        frame_data[key] = value[idx]
                    else:
                        # For scalar values or non-batched data, just copy as is
                        frame_data[key] = value

                output[system_id][frame_id] = frame_data
                collected_frames.add(frame_key)
            if len(collected_frames) == nframes:
                return output

        raise AssertionError(
            f"Collected {len(collected_frames)} of {nframes} expected frames"
        )

    @staticmethod
    def check_sampled_data(
        ref_data: dict[int, dict], test_data: dict[int, dict], label_kw: str
    ):
        """Compare sampled data between reference and test datasets.

        Args:
            ref_data: Reference data dictionary organized by system and frame IDs
            test_data: Test data dictionary organized by system and frame IDs
            label_kw: Key of the label to compare (e.g., "energy", "force")

        Raises
        ------
        AssertionError: If the data doesn't match between reference and test
        """
        assert ref_data.keys() == test_data.keys()
        for sid in ref_data:
            ref_sys = ref_data[sid]
            test_sys = test_data[sid]
            assert ref_sys.keys() == test_sys.keys()
            for fid in ref_sys:
                ref_label = to_numpy_array(ref_sys[fid][label_kw])
                test_label = to_numpy_array(test_sys[fid][label_kw])
                np.testing.assert_allclose(ref_label, test_label)
