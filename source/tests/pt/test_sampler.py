# SPDX-License-Identifier: LGPL-3.0-or-later
import json
import unittest
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch
from torch.utils.data import (
    DataLoader,
)

import deepmd.pt.utils.dataloader as pt_dataloader
from deepmd.data.sampling import (
    compute_total_numb_batch,
)
from deepmd.dpmodel.train.probability import (
    resolve_model_prob,
)
from deepmd.pt.utils import (
    dp_random,
)


class _SerialPool:
    def __init__(self, *args, **kwargs) -> None:
        pass

    def __enter__(self) -> "_SerialPool":  # noqa: PYI034
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False

    def map(self, func, iterable):
        return [func(item) for item in iterable]


@pytest.mark.cpu_ci
class TestSampler(unittest.TestCase):
    def setUp(self) -> None:
        self._monkeypatch = pytest.MonkeyPatch()
        # Avoid SemLock/CUDA initialization failures in restricted CI by forcing a serial pool.
        self._monkeypatch.setattr(pt_dataloader, "Pool", _SerialPool)
        with open(str(Path(__file__).parent / "water/se_e2_a.json")) as fin:
            content = fin.read()
        config = json.loads(content)
        data_dir = Path(__file__).parent / "water/data"
        self.systems = [str(data_dir / name) for name in ("data_0", "data_1", "single")]
        self.type_map = config["model"]["type_map"]
        self.batch_size = config["training"]["training_data"]["batch_size"]
        self.my_dataset = pt_dataloader.DpLoaderSet(
            self.systems,
            self.batch_size,
            self.type_map,
            seed=10,
            shuffle=False,
        )

    def tearDown(self) -> None:
        self._monkeypatch.undo()

    def _make_dataloader(
        self, dataset: pt_dataloader.DpLoaderSet, sampler
    ) -> DataLoader:
        return DataLoader(
            dataset,
            sampler=sampler,
            batch_size=None,
            num_workers=0,
            drop_last=False,
            collate_fn=lambda batch: batch,
        )

    def _normalize_probs(self, weights: np.ndarray) -> np.ndarray:
        weights = np.asarray(weights, dtype=np.float64)
        return weights / np.sum(weights)

    def _sample_sid_counts(
        self, dataloader: DataLoader, num_steps: int, nsystems: int
    ) -> np.ndarray:
        # === Step 1. Initialize Counters ===
        counts = np.zeros(nsystems, dtype=np.int64)
        # === Step 2. Sample Steps ===
        with torch.device("cpu"):
            iterator = iter(dataloader)
            for _ in range(num_steps):
                try:
                    batch_data = next(iterator)
                except StopIteration:
                    iterator = iter(dataloader)
                    batch_data = next(iterator)
                sid = batch_data["sid"]
                if hasattr(sid, "item"):
                    sid = sid.item()
                counts[int(sid)] += 1
        return counts

    def _sample_multitask_counts(
        self,
        dataloaders: dict[str, DataLoader],
        model_prob: np.ndarray,
        num_steps: int,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        # === Step 1. Initialize Counters ===
        model_keys = list(dataloaders.keys())
        model_counts = np.zeros(len(model_keys), dtype=np.int64)
        sid_counts = {
            model_key: np.zeros(len(dataloaders[model_key].dataset), dtype=np.int64)
            for model_key in model_keys
        }
        # === Step 2. Build Iterators and Sample Steps ===
        with torch.device("cpu"):
            iters = {
                model_key: iter(dataloaders[model_key]) for model_key in model_keys
            }
            for _ in range(num_steps):
                model_index = dp_random.choice(
                    np.arange(len(model_keys), dtype=np.int_), p=model_prob
                )
                model_key = model_keys[int(model_index)]
                model_counts[int(model_index)] += 1
                try:
                    batch_data = next(iters[model_key])
                except StopIteration:
                    iters[model_key] = iter(dataloaders[model_key])
                    batch_data = next(iters[model_key])
                sid = batch_data["sid"]
                if hasattr(sid, "item"):
                    sid = sid.item()
                sid_counts[model_key][int(sid)] += 1
        return model_counts, sid_counts

    def test_sampler_debug_info(self) -> None:
        dataloader = DataLoader(
            self.my_dataset,
            sampler=pt_dataloader.get_weighted_sampler(
                self.my_dataset, prob_style="prob_sys_size"
            ),
            batch_size=None,
            num_workers=0,  # setting to 0 diverges the behavior of its iterator; should be >=1
            drop_last=False,
        )
        with torch.device("cpu"):
            batch_data = next(iter(dataloader))
        sid = batch_data["sid"]
        fid = batch_data["fid"][0]
        coord = batch_data["coord"].squeeze(0)
        frame = self.my_dataset.systems[sid].__getitem__(fid)
        self.assertTrue(np.allclose(coord, frame["coord"]))

    def test_grouping_preserves_default_model_probabilities(self) -> None:
        system = self.systems[0]
        grouped = pt_dataloader.create_dataset(
            [
                {"systems": [system] * 2, "batch_size": 1},
                {"systems": [system] * 3, "batch_size": 1},
            ],
            self.type_map,
        )
        flat = pt_dataloader.create_dataset(
            {"systems": [system] * 5, "batch_size": 1}, self.type_map
        )
        single = pt_dataloader.create_dataset(
            {"systems": system, "batch_size": 1}, self.type_map
        )
        probabilities = [
            resolve_model_prob(
                ["large", "small"], None, {"large": data, "small": single}
            )
            for data in (flat, grouped)
        ]
        np.testing.assert_allclose(probabilities, [[5 / 6, 1 / 6]] * 2)

    def test_sampler_probabilities(self) -> None:
        counts = np.asarray(self.my_dataset.index, dtype=np.float64)
        cases = (
            ({"auto_prob": "prob_uniform"}, np.full(3, 1.0 / 3)),
            ({"auto_prob": "prob_sys_size"}, counts / counts.sum()),
            (
                {"sys_probs": None, "auto_prob": "prob_sys_size;0:1:0.2;1:3:0.8"},
                np.r_[0.2, 0.8 * counts[1:] / counts[1:].sum()],
            ),
            (
                {"sys_probs": [0.1, 0.4, 0.5], "auto_prob": "prob_sys_size"},
                [0.1, 0.4, 0.5],
            ),
        )
        for params, expected in cases:
            with self.subTest(params=params):
                sampler = pt_dataloader.get_sampler_from_params(self.my_dataset, params)
                np.testing.assert_allclose(sampler.weights.numpy(), expected)

    def test_sampling_stability_single_task(self) -> None:
        # === Step 1. Build Dataset and Sampler ===
        dataset_epoch = self.my_dataset
        sys_probs = [0.2, 0.3, 0.5]
        params = {"sys_probs": sys_probs, "auto_prob": "prob_sys_size"}
        sampler_epoch = pt_dataloader.get_sampler_from_params(dataset_epoch, params)
        nbatches = np.asarray(dataset_epoch.index, dtype=np.float64)
        total_numb_batch = compute_total_numb_batch(
            nbatches, np.asarray(sampler_epoch.weights)
        )
        num_epoch = 1.5
        num_steps = int(np.ceil(num_epoch * total_numb_batch))
        probs = self._normalize_probs(np.asarray(sampler_epoch.weights))

        # === Step 2. Sample Using Derived Steps ===
        torch.manual_seed(123)
        dataloader_epoch = self._make_dataloader(dataset_epoch, sampler_epoch)
        counts_epoch = self._sample_sid_counts(
            dataloader_epoch, num_steps, len(dataset_epoch)
        )
        empirical_epoch = counts_epoch / float(num_steps)
        self.assertTrue(np.allclose(empirical_epoch, probs, atol=0.1))

        # === Step 3. Sample Using Explicit Steps ===
        dataset_steps = pt_dataloader.DpLoaderSet(
            self.systems,
            self.batch_size,
            self.type_map,
            seed=10,
            shuffle=False,
        )
        sampler_steps = pt_dataloader.get_sampler_from_params(dataset_steps, params)
        torch.manual_seed(123)
        dataloader_steps = self._make_dataloader(dataset_steps, sampler_steps)
        counts_steps = self._sample_sid_counts(
            dataloader_steps, num_steps, len(dataset_steps)
        )
        self.assertTrue(np.array_equal(counts_epoch, counts_steps))

    def test_sampling_stability_multi_task(self) -> None:
        # === Step 1. Build Datasets and Samplers ===
        model_keys = ["model_1", "model_2"]
        systems_1 = self.systems[:2]
        systems_2 = self.systems[1:]
        dataset_1 = pt_dataloader.DpLoaderSet(
            systems_1,
            self.batch_size,
            self.type_map,
            seed=10,
            shuffle=False,
        )
        dataset_2 = pt_dataloader.DpLoaderSet(
            systems_2,
            self.batch_size,
            self.type_map,
            seed=10,
            shuffle=False,
        )
        sampler_1 = pt_dataloader.get_sampler_from_params(
            dataset_1, {"sys_probs": [0.7, 0.3], "auto_prob": "prob_sys_size"}
        )
        sampler_2 = pt_dataloader.get_sampler_from_params(
            dataset_2, {"sys_probs": [0.4, 0.6], "auto_prob": "prob_sys_size"}
        )
        probs_1 = self._normalize_probs(np.asarray(sampler_1.weights))
        probs_2 = self._normalize_probs(np.asarray(sampler_2.weights))
        per_task_total = np.array(
            [
                compute_total_numb_batch(
                    np.asarray(dataset_1.index, dtype=np.float64),
                    np.asarray(sampler_1.weights),
                ),
                compute_total_numb_batch(
                    np.asarray(dataset_2.index, dtype=np.float64),
                    np.asarray(sampler_2.weights),
                ),
            ],
            dtype=np.float64,
        )
        num_epoch_dict = {model_keys[0]: 1.5, model_keys[1]: 0.8}
        target_steps = np.array(
            [
                num_epoch_dict[model_keys[0]] * per_task_total[0],
                num_epoch_dict[model_keys[1]] * per_task_total[1],
            ],
            dtype=np.float64,
        )
        total_target_steps = float(np.sum(target_steps))
        model_prob = target_steps / total_target_steps
        num_steps = int(np.ceil(total_target_steps))

        # === Step 2. Sample Using Derived Steps ===
        dataloaders_epoch = {
            model_keys[0]: self._make_dataloader(dataset_1, sampler_1),
            model_keys[1]: self._make_dataloader(dataset_2, sampler_2),
        }
        dp_random.seed(321)
        torch.manual_seed(321)
        model_counts_epoch, sid_counts_epoch = self._sample_multitask_counts(
            dataloaders_epoch, model_prob, num_steps
        )
        model_freq_epoch = model_counts_epoch / float(num_steps)
        self.assertTrue(np.allclose(model_freq_epoch, model_prob, atol=0.1))
        if model_counts_epoch[0] == 0 or model_counts_epoch[1] == 0:
            raise AssertionError("Model sampling produced zero counts for a task.")
        self.assertTrue(
            np.allclose(
                sid_counts_epoch[model_keys[0]] / model_counts_epoch[0],
                probs_1,
                atol=0.1,
            )
        )
        self.assertTrue(
            np.allclose(
                sid_counts_epoch[model_keys[1]] / model_counts_epoch[1],
                probs_2,
                atol=0.1,
            )
        )

        # === Step 3. Sample Using Explicit Steps ===
        dataset_1b = pt_dataloader.DpLoaderSet(
            systems_1,
            self.batch_size,
            self.type_map,
            seed=10,
            shuffle=False,
        )
        dataset_2b = pt_dataloader.DpLoaderSet(
            systems_2,
            self.batch_size,
            self.type_map,
            seed=10,
            shuffle=False,
        )
        sampler_1b = pt_dataloader.get_sampler_from_params(
            dataset_1b, {"sys_probs": [0.7, 0.3], "auto_prob": "prob_sys_size"}
        )
        sampler_2b = pt_dataloader.get_sampler_from_params(
            dataset_2b, {"sys_probs": [0.4, 0.6], "auto_prob": "prob_sys_size"}
        )
        dataloaders_steps = {
            model_keys[0]: self._make_dataloader(dataset_1b, sampler_1b),
            model_keys[1]: self._make_dataloader(dataset_2b, sampler_2b),
        }
        dp_random.seed(321)
        torch.manual_seed(321)
        model_counts_steps, sid_counts_steps = self._sample_multitask_counts(
            dataloaders_steps, model_prob, num_steps
        )
        self.assertTrue(np.array_equal(model_counts_epoch, model_counts_steps))
        self.assertTrue(
            np.array_equal(
                sid_counts_epoch[model_keys[0]], sid_counts_steps[model_keys[0]]
            )
        )
        self.assertTrue(
            np.array_equal(
                sid_counts_epoch[model_keys[1]], sid_counts_steps[model_keys[1]]
            )
        )


if __name__ == "__main__":
    unittest.main()
