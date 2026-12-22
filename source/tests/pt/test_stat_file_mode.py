# SPDX-License-Identifier: LGPL-3.0-or-later
import json
from pathlib import (
    Path,
)
from typing import (
    Any,
)
from unittest.mock import (
    Mock,
    patch,
)

import h5py
import numpy as np
import pytest
import torch
from dargs.dargs import (
    ArgumentValueError,
)

from deepmd.pt.entrypoints.main import (
    get_trainer,
)
from deepmd.pt.model.model import (
    get_model,
)
from deepmd.pt.train.training import (
    Trainer,
)
from deepmd.pt.utils.env import (
    DEVICE,
)
from deepmd.pt.utils.stat import (
    compute_output_stats,
    scan_redu_stats,
)
from deepmd.utils.argcheck import (
    normalize,
)
from deepmd.utils.out_stat import (
    ReduScanResult,
    ReduStatAccumulator,
    ReduStatScanner,
)
from deepmd.utils.stat_file import (
    StatFileSpec,
    _output_scan_versions,
    open_stat_file,
)


def _load_dpa4_example() -> dict[str, Any]:
    """Load the DPA4 example used by configuration validation tests."""
    example_path = (
        Path(__file__).resolve().parents[3]
        / "examples"
        / "water"
        / "dpa4"
        / "input.json"
    )
    with example_path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _load_pt_training_example() -> dict[str, Any]:
    """Load a minimal PT training configuration with absolute data paths."""
    test_root = Path(__file__).resolve().parent
    with (test_root / "water" / "se_atten.json").open(encoding="utf-8") as stream:
        config = json.load(stream)
    systems = [str(test_root / "water" / "data" / "single")]
    config["training"]["training_data"]["systems"] = systems
    config["training"]["validation_data"]["systems"] = systems
    config["training"]["numb_steps"] = 0
    return config


def _energy_model_params() -> dict[str, Any]:
    """Build a minimal PT energy-model configuration."""
    return {
        "type_map": ["O", "H"],
        "descriptor": {
            "type": "se_e2_a",
            "sel": [4, 4],
            "rcut": 3.0,
            "rcut_smth": 2.5,
            "neuron": [4, 8],
            "axis_neuron": 4,
            "precision": "float64",
        },
        "fitting_net": {
            "type": "ener",
            "neuron": [8],
            "precision": "float64",
        },
    }


def _energy_stat_sample() -> list[dict[str, Any]]:
    """Build statistics data for the minimal PT energy model."""
    return [
        {
            "coord": torch.tensor(
                [
                    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                    [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]],
                ],
                dtype=torch.float64,
                device=DEVICE,
            ),
            "atype": torch.tensor(
                [[0, 0], [1, 1]],
                dtype=torch.int64,
                device=DEVICE,
            ),
            "box": None,
            "natoms": torch.tensor(
                [[2, 2, 2, 0], [2, 2, 0, 2]],
                dtype=torch.int64,
                device=DEVICE,
            ),
            "energy": torch.tensor(
                [[2.0], [4.0]],
                dtype=torch.float64,
                device=DEVICE,
            ),
            "find_energy": np.float32(1.0),
        }
    ]


def _energy_scan_sampler(bias: float) -> Mock:
    """A stat sampler carrying a full-data scanner that fits a constant bias."""
    sampler = Mock(return_value=_energy_stat_sample())
    natoms = np.array([[2, 0], [0, 2]], dtype=np.float64)

    def scan(ntypes: int, keys: tuple, intensive: bool) -> ReduScanResult:
        accumulator = ReduStatAccumulator(ntypes, 1, [1], intensive=intensive)
        accumulator.add(natoms.sum(axis=1, keepdims=True) * bias, natoms)
        return ReduScanResult(
            stats={"energy": accumulator},
            natoms_total=natoms.sum(axis=0).astype(np.int64),
            nframes=natoms.shape[0],
        )

    sampler.redu_stat_scanner = ReduStatScanner(scan)
    return sampler


def test_full_scan_replaces_a_sampled_cache(tmp_path: Path) -> None:
    stat_file = tmp_path / "stat.hdf5"
    sampled = _compute_energy_stats(stat_file, Mock(return_value=_energy_stat_sample()))
    # Sampled statistics carry no full-scan claim.
    assert not _full_scan_claim(stat_file)
    with h5py.File(stat_file, "r") as file:
        assert set(file) == {
            "bias_atom_energy",
            "std_atom_energy",
            "preset_bias_energy",
            "output_type_mask_energy",
            "output_fitting_mode_energy",
        }

    # those values were estimated from batches, which is what the flag exists
    # to replace, so the scan must win over the cache
    scanned = _compute_energy_stats(stat_file, _energy_scan_sampler(7.0))
    assert _full_scan_claim(stat_file)
    np.testing.assert_allclose(scanned, 7.0)
    assert not np.allclose(sampled, 7.0)

    # a second full-scan run is a cache hit and must neither sample nor rescan
    rescanner = _energy_scan_sampler(9.0)
    np.testing.assert_allclose(_compute_energy_stats(stat_file, rescanner), 7.0)
    rescanner.assert_not_called()


def _full_scan_claim(stat_file: Path) -> bool:
    with open_stat_file(StatFileSpec(str(stat_file), "read")) as stat_path:
        return bool(_output_scan_versions(stat_path, ["energy"])["energy"])


def _compute_energy_stats(stat_file: Path, sampler: Mock) -> np.ndarray:
    with open_stat_file(StatFileSpec(str(stat_file))) as stat_path:
        assert stat_path is not None
        bias, _ = compute_output_stats(
            sampler,
            ntypes=2,
            keys=["energy"],
            stat_file_path=stat_path,
            atom_exclude_types=[],
        )
    return bias["energy"].cpu().numpy()


def test_sampled_recompute_withdraws_the_full_scan_claim(tmp_path: Path) -> None:
    stat_file = tmp_path / "stat.hdf5"
    _compute_energy_stats(stat_file, _energy_scan_sampler(7.0))
    assert _full_scan_claim(stat_file)

    # an incomplete pair forces a recomputation, here from sampled batches
    with h5py.File(stat_file, "a") as file:
        del file["std_atom_energy"]
    sampled = _compute_energy_stats(stat_file, Mock(return_value=_energy_stat_sample()))

    assert not _full_scan_claim(stat_file)
    assert not np.allclose(sampled, 7.0)


def test_incomplete_full_scan_is_refitted_after_interruption(tmp_path: Path) -> None:
    stat_file = tmp_path / "stat.hdf5"
    _compute_energy_stats(stat_file, _energy_scan_sampler(7.0))
    assert _full_scan_claim(stat_file)

    with h5py.File(stat_file, "a") as file:
        del file["std_atom_energy"]
    with (
        patch(
            "deepmd.pt.utils.stat.save_output_stats",
            side_effect=RuntimeError("interrupted"),
        ),
        pytest.raises(RuntimeError, match="interrupted"),
    ):
        _compute_energy_stats(stat_file, Mock(return_value=_energy_stat_sample()))

    np.testing.assert_allclose(
        _compute_energy_stats(stat_file, _energy_scan_sampler(9.0)), 9.0
    )


def test_default_stat_file_mode_remains_writable(tmp_path: Path) -> None:
    stat_file = tmp_path / "stat.hdf5"
    with open_stat_file(StatFileSpec(str(stat_file))) as stat_path:
        assert stat_path is not None
        assert stat_path.mode == "a"
        (stat_path / "value").save_numpy(np.array([1.0]))
        assert (stat_path / "value").load_numpy().tolist() == [1.0]


def test_read_stat_file_mode_reads_existing_cache(tmp_path: Path) -> None:
    stat_file = tmp_path / "stat.hdf5"
    with h5py.File(stat_file, "w") as file:
        file.create_dataset("value", data=[1.0])

    with open_stat_file(StatFileSpec(str(stat_file), "read")) as stat_path:
        assert stat_path is not None
        assert stat_path.mode == "r"
        assert (stat_path / "value").load_numpy().tolist() == [1.0]


def test_read_stat_file_mode_requires_existing_cache(tmp_path: Path) -> None:
    stat_file = tmp_path / "missing.hdf5"
    with pytest.raises(FileNotFoundError, match="does not exist in read mode"):
        with open_stat_file(StatFileSpec(str(stat_file), "read")):
            pass


def test_read_stat_file_mode_requires_cache_path() -> None:
    with pytest.raises(ValueError, match="requires `stat_file`"):
        StatFileSpec(None, "read")


def test_frozen_initialization_does_not_open_read_cache(tmp_path: Path) -> None:
    config = _load_pt_training_example()
    missing_cache = tmp_path / "missing.hdf5"
    config["training"]["stat_file"] = str(missing_cache)
    config["training"]["stat_file_mode"] = "read"
    frozen_model = Mock()
    frozen_model.state_dict.return_value = {}

    with patch(
        "deepmd.pt.train.training.torch.jit.load",
        return_value=frozen_model,
    ) as load_frozen:
        trainer = get_trainer(config, init_frz_model="model.pth")

    load_frozen.assert_called_once()
    assert trainer.model is not None
    assert not missing_cache.exists()


def test_read_stat_file_mode_rejects_incomplete_statistics_cache(
    tmp_path: Path,
) -> None:
    stat_file = tmp_path / "stat.hdf5"
    with h5py.File(stat_file, "w") as file:
        file.create_dataset("bias_atom_energy", data=np.zeros((1, 1)))

    with open_stat_file(StatFileSpec(str(stat_file), "read")) as stat_path:
        assert stat_path is not None
        with pytest.raises(FileNotFoundError, match="std_atom_energy"):
            compute_output_stats(
                lambda: pytest.fail("read-only statistics must not sample data"),
                ntypes=1,
                keys=["energy"],
                stat_file_path=stat_path,
                atom_exclude_types=[],
            )


def test_read_stat_file_mode_loads_complete_cache_from_two_readers(
    tmp_path: Path,
) -> None:
    stat_file = tmp_path / "stat.hdf5"
    with h5py.File(stat_file, "w") as file:
        file.create_dataset("bias_atom_energy", data=np.zeros((1, 1)))
        file.create_dataset("std_atom_energy", data=np.ones((1, 1)))
        file.create_dataset("preset_bias_energy", data=np.empty(0))
        file.create_dataset("output_type_mask_energy", data=np.ones(1, dtype=bool))
        file.create_dataset("output_fitting_mode_energy", data=[True, False])

    spec = StatFileSpec(str(stat_file), "read")
    with open_stat_file(spec) as reader_one, open_stat_file(spec) as reader_two:
        assert reader_one is not None
        assert reader_two is not None
        for reader in (reader_one, reader_two):
            bias, std = compute_output_stats(
                lambda: pytest.fail("complete read-only cache must not sample data"),
                ntypes=1,
                keys=["energy"],
                stat_file_path=reader,
                atom_exclude_types=[],
            )
            assert bias["energy"].shape == (1, 1)
            assert std["energy"].shape == (1, 1)


def test_distributed_statistics_failure_reaches_peer_rank() -> None:
    trainer = Trainer.__new__(Trainer)
    trainer.is_distributed = True
    trainer.rank = 1
    action = Mock()

    def report_chief_failure(holder: list[bool], **_: Any) -> None:
        holder[0] = True

    with (
        patch(
            "deepmd.pt.train.training.dist.broadcast_object_list",
            side_effect=report_chief_failure,
        ),
        pytest.raises(RuntimeError, match="Rank 0 failed during statistics"),
    ):
        trainer._run_stat_on_chief(action, operation="statistics initialization")

    action.assert_not_called()


def test_update_mode_recomputes_partial_multi_output_cache(tmp_path: Path) -> None:
    stat_file = tmp_path / "stat.hdf5"
    sampled = _energy_stat_sample()
    sampled[0]["property"] = torch.tensor(
        [[1.0], [3.0]],
        dtype=torch.float64,
        device=DEVICE,
    )
    sampled[0]["find_property"] = np.float32(1.0)
    sample_count = 0

    def sample() -> list[dict[str, Any]]:
        nonlocal sample_count
        sample_count += 1
        return sampled

    with open_stat_file(StatFileSpec(str(stat_file))) as stat_path:
        assert stat_path is not None
        (stat_path / "bias_atom_energy").save_numpy(np.full((2, 1), 100.0))
        (stat_path / "bias_atom_property").save_numpy(np.full((2, 1), 100.0))
        (stat_path / "std_atom_energy").save_numpy(np.full((2, 1), 100.0))
        bias, std = compute_output_stats(
            sample,
            ntypes=2,
            keys=["energy", "property"],
            stat_file_path=stat_path,
            atom_exclude_types=[],
        )

        assert sample_count == 1
        assert set(bias) == {"energy", "property"}
        assert set(std) == {"energy", "property"}

    with h5py.File(stat_file, "r") as file:
        assert set(file) == {
            "bias_atom_energy",
            "bias_atom_property",
            "std_atom_energy",
            "std_atom_property",
            "preset_bias_energy",
            "output_type_mask_energy",
            "output_fitting_mode_energy",
            "preset_bias_property",
            "output_type_mask_property",
            "output_fitting_mode_property",
        }
        assert not np.all(file["bias_atom_energy"][:] == 100.0)


def test_update_mode_replaces_orphaned_output_pair(tmp_path: Path) -> None:
    stat_file = tmp_path / "stat.hdf5"
    with h5py.File(stat_file, "w") as file:
        file.create_dataset("bias_atom_property", data=np.zeros((2, 1)))

    sampler = Mock(return_value=_energy_stat_sample())
    with open_stat_file(StatFileSpec(str(stat_file))) as stat_path:
        assert stat_path is not None
        bias, std = compute_output_stats(
            sampler,
            ntypes=2,
            keys=["energy", "property"],
            stat_file_path=stat_path,
            atom_exclude_types=[],
        )

    sampler.assert_called_once_with()
    assert set(bias) == {"energy"}
    assert set(std) == {"energy"}
    with h5py.File(stat_file, "r") as file:
        assert set(file) == {
            "bias_atom_energy",
            "std_atom_energy",
            "preset_bias_energy",
            "output_type_mask_energy",
            "output_fitting_mode_energy",
        }
    original = stat_file.read_bytes()

    sampler.reset_mock(side_effect=True)
    sampler.side_effect = AssertionError(
        "A complete update cache must not sample data."
    )
    with open_stat_file(StatFileSpec(str(stat_file))) as stat_path:
        assert stat_path is not None
        bias, std = compute_output_stats(
            sampler,
            ntypes=2,
            keys=["energy", "property"],
            stat_file_path=stat_path,
            atom_exclude_types=[],
        )

    sampler.assert_not_called()
    assert set(bias) == {"energy"}
    assert set(std) == {"energy"}
    assert stat_file.read_bytes() == original


def test_energy_model_reloads_update_cache_in_read_mode(tmp_path: Path) -> None:
    sampled = _energy_stat_sample()
    stat_file = tmp_path / "stat.hdf5"

    with open_stat_file(StatFileSpec(str(stat_file))) as update_path:
        assert update_path is not None
        update_model = get_model(_energy_model_params()).to(DEVICE)
        update_model.compute_or_load_stat(lambda: sampled, update_path)
        stat_root = update_path / "O H"
        assert (stat_root / "bias_atom_energy").is_file()
        assert not (stat_root / "bias_atom_mask").is_file()
    original = stat_file.read_bytes()

    with open_stat_file(StatFileSpec(str(stat_file), "read")) as read_path:
        assert read_path is not None
        read_model = get_model(_energy_model_params()).to(DEVICE)
        read_model.compute_or_load_stat(
            lambda: pytest.fail("complete read-only cache must not sample data"),
            read_path,
        )
    assert stat_file.read_bytes() == original


def test_energy_model_reuses_update_cache_without_modifying_hdf5(
    tmp_path: Path,
) -> None:
    stat_file = tmp_path / "stat.hdf5"
    with open_stat_file(StatFileSpec(str(stat_file))) as stat_path:
        assert stat_path is not None
        model = get_model(_energy_model_params()).to(DEVICE)
        model.compute_or_load_stat(_energy_stat_sample, stat_path)
    original = stat_file.read_bytes()

    with open_stat_file(StatFileSpec(str(stat_file))) as stat_path:
        assert stat_path is not None
        model = get_model(_energy_model_params()).to(DEVICE)
        model.compute_or_load_stat(
            lambda: pytest.fail("complete update cache must not sample data"),
            stat_path,
        )

    assert stat_file.read_bytes() == original


def test_read_mode_rejects_missing_descriptor_stats_before_sampling(
    tmp_path: Path,
) -> None:
    stat_file = tmp_path / "stat.hdf5"
    with h5py.File(stat_file, "w") as file:
        file.create_group("O H")

    with open_stat_file(StatFileSpec(str(stat_file), "read")) as read_path:
        assert read_path is not None
        model = get_model(_energy_model_params()).to(DEVICE)
        with pytest.raises(FileNotFoundError, match="environment statistics"):
            model.compute_or_load_stat(
                lambda: pytest.fail("read-only cache miss must not sample data"),
                read_path,
            )

    with h5py.File(stat_file, "r") as file:
        assert list(file.keys()) == ["O H"]
        assert len(file["O H"]) == 0


def test_read_mode_rejects_partial_descriptor_stats_before_sampling(
    tmp_path: Path,
) -> None:
    stat_file = tmp_path / "stat.hdf5"
    with open_stat_file(StatFileSpec(str(stat_file))) as update_path:
        assert update_path is not None
        model = get_model(_energy_model_params()).to(DEVICE)
        model.compute_or_load_stat(_energy_stat_sample, update_path)

    with h5py.File(stat_file, "r+") as file:
        type_map_group = file["O H"]
        descriptor_groups = [
            value for value in type_map_group.values() if isinstance(value, h5py.Group)
        ]
        assert len(descriptor_groups) == 1
        del descriptor_groups[0]["r_0"]

    with open_stat_file(StatFileSpec(str(stat_file), "read")) as read_path:
        assert read_path is not None
        model = get_model(_energy_model_params()).to(DEVICE)
        with pytest.raises(FileNotFoundError, match="'r_0'"):
            model.compute_or_load_stat(
                lambda: pytest.fail("partial read-only cache must not sample data"),
                read_path,
            )


def test_stat_file_mode_configuration_validation() -> None:
    config = _load_dpa4_example()
    config["training"].pop("stat_file_mode")
    normalized = normalize(config)
    assert normalized["training"]["stat_file_mode"] == "update"

    config["training"]["stat_file_mode"] = "read"
    normalized = normalize(config)
    assert normalized["training"]["stat_file_mode"] == "read"

    config["training"]["stat_file_mode"] = "invalid"
    with pytest.raises(ArgumentValueError, match="stat_file_mode"):
        normalize(config)

    config["training"]["stat_file_mode"] = "read"
    config["training"].pop("stat_file")
    with pytest.raises(ValueError, match="stat_file_mode"):
        normalize(config)


def test_full_delta_bias_includes_late_type_and_preserves_absolute_cache(
    tmp_path: Path,
) -> None:
    full = _energy_stat_sample()[0]
    frames = [
        {k: v[i : i + 1] if isinstance(v, torch.Tensor) else v for k, v in full.items()}
        for i in range(2)
    ]
    for frame in frames:
        frame["pair_margin"] = torch.ones(1, device=DEVICE)
        frame["find_pair_margin"] = np.float32(1.0)
    rejected = dict(
        frames[1],
        pair_margin=torch.zeros(1, device=DEVICE),
        energy=100 * full["energy"][1:],
    )
    loader = torch.utils.data.DataLoader(
        [*frames, rejected], batch_size=None, collate_fn=lambda frame: frame
    )
    sampled = Mock(return_value=frames[:1])
    cache = tmp_path / "absolute.hdf5"
    _compute_energy_stats(cache, _energy_scan_sampler(7.0))
    sampled.redu_stat_scanner = ReduStatScanner(
        lambda ntypes, keys, intensive, **kwargs: scan_redu_stats(
            [loader], ntypes, keys, intensive, min_pair_dist=1.0, **kwargs
        )
    )
    counts = full["natoms"][:, 2:].cpu().numpy()
    labels = full["energy"].cpu().numpy()
    for scale in (0.25, 0.5):

        def forward(coord, atype, box, **kwargs):
            return {"energy": ((atype.to(coord.dtype) + 1) * scale).unsqueeze(-1)}

        with open_stat_file(StatFileSpec(str(cache))) as stat_path:
            bias, _ = compute_output_stats(
                sampled, 2, ["energy"], stat_file_path=stat_path, model_forward=forward
            )
        expected = np.linalg.lstsq(
            counts, labels - counts @ np.array([[scale], [2 * scale]]), rcond=None
        )[0]
        np.testing.assert_allclose(bias["energy"].cpu().numpy().reshape(2, 1), expected)
    assert _full_scan_claim(cache)
    np.testing.assert_allclose(
        _compute_energy_stats(cache, _energy_scan_sampler(99.0)), 7.0
    )


@pytest.mark.parametrize("full_scan", [False, True])
def test_intensive_delta_bias_excludes_masked_atoms(full_scan) -> None:
    sample = _energy_stat_sample()[0]
    frame = {
        key: value[:1] if isinstance(value, torch.Tensor) else value
        for key, value in sample.items()
    }
    frame["atype"] = frame["atype"].new_tensor([[0, 1]])
    frame["natoms"] = frame["natoms"].new_tensor([[2, 2, 1, 1]])
    params = _energy_model_params()
    params["atom_exclude_types"] = [1]
    params["fitting_net"].update(type="property", property_name="foo", intensive=True)
    model = get_model(params).to(DEVICE)
    frame["foo"] = model(frame["coord"], frame["atype"])["foo"].detach() + 2.0
    frame["find_foo"] = np.float32(1.0)
    excluded = dict(
        frame,
        atype=torch.ones_like(frame["atype"]),
        natoms=frame["natoms"].new_tensor([[2, 2, 0, 2]]),
        foo=frame["foo"] + 100,
    )
    loader = torch.utils.data.DataLoader(
        [frame, excluded], batch_size=None, collate_fn=lambda item: item
    )
    sampled = Mock(return_value=[frame])
    sampled.redu_stat_scanner = ReduStatScanner(
        lambda ntypes, keys, intensive, **kwargs: scan_redu_stats(
            [loader], ntypes, keys, intensive, **kwargs
        )
    )

    old_bias = model.get_out_bias().detach().clone()
    model.change_out_bias(sampled if full_scan else [frame, excluded])
    delta = (model.get_out_bias() - old_bias).detach().cpu().numpy().ravel()
    np.testing.assert_allclose(delta, [2.0, 0.0])

    loader = torch.utils.data.DataLoader(
        [excluded], batch_size=None, collate_fn=lambda item: item
    )
    sampled.return_value = [excluded]
    before = model.get_out_bias().detach().clone()
    with pytest.raises(RuntimeError, match="Fail to compute stat"):
        model.change_out_bias(sampled if full_scan else [excluded])
    torch.testing.assert_close(model.get_out_bias(), before)


@pytest.mark.parametrize("distinguish", [False, True])
def test_residual_fit_with_excluded_frame(distinguish):
    sample = _energy_stat_sample()[0]
    frames = []
    for index, residual in enumerate([2.0, 10.0, 100.0]):
        frames.append(
            dict(
                sample,
                coord=sample["coord"][:1],
                atype=torch.full_like(sample["atype"][:1], index),
                natoms=sample["natoms"].new_tensor(
                    [[2, 2, *[2 * int(i == index) for i in range(3)]]]
                ),
                energy=sample["energy"].new_tensor([[residual + 2.0]]),
            )
        )
    loader = torch.utils.data.DataLoader(
        frames, batch_size=None, collate_fn=lambda item: item
    )
    sampled = Mock(return_value=frames)
    sampled.redu_stat_scanner = ReduStatScanner(
        lambda ntypes, keys, intensive, **kwargs: scan_redu_stats(
            [loader], ntypes, keys, intensive, **kwargs
        )
    )

    def forward(coord, atype, box, **kwargs):
        return {"energy": torch.ones_like(coord[..., :1])}

    for data in (frames, sampled):
        bias, _ = compute_output_stats(
            data,
            3,
            ["energy"],
            model_forward=forward,
            atom_exclude_types=[2],
            stats_distinguish_types=distinguish,
        )
        np.testing.assert_allclose(
            bias["energy"].cpu().numpy().ravel()[:2],
            [1.0, 5.0] if distinguish else [3.0, 3.0],
        )


def test_full_intensive_scan_masks_before_normalization(monkeypatch):
    from deepmd.pt.utils import (
        stat,
    )
    from deepmd.utils.out_stat import (
        ReduStatScanner,
    )

    batch = {
        "find_energy": 1.0,
        "natoms": torch.tensor([[2, 2, 1, 1], [1, 1, 0, 1]], device="cpu"),
        "energy": torch.tensor([[2.0], [99.0]], device="cpu"),
    }
    monkeypatch.setattr(stat, "_full_pass_loader", lambda loader: loader)
    scanner = ReduStatScanner(
        lambda n, keys, intensive, **kwargs: stat.scan_redu_stats(
            [[batch]], n, keys, intensive, **kwargs
        )
    )
    for distinguish in (True, False):
        fitted, _ = compute_output_stats(
            [batch],
            2,
            ["energy"],
            intensive=True,
            atom_exclude_types=[1],
            stats_distinguish_types=distinguish,
        )
        assert fitted["energy"].flatten()[0].item() == pytest.approx(2)
    with pytest.raises(RuntimeError, match="no retained frames"):
        compute_output_stats(
            [batch], 2, ["energy"], intensive=True, atom_exclude_types=[0, 1]
        )
    result = scanner.scan(2, ["energy"], True, type_mask=np.array([1, 0]))
    bias, _ = result.stats["energy"].solve()
    np.testing.assert_allclose(bias.ravel(), [2, 0])
    assert result.stats["energy"].nframes == 1
    assert scanner.scan(2, ["energy"], True, type_mask=np.array([0, 1])) is not result

    np.testing.assert_array_equal(result.natoms_total, [1, 2])
    assert result.nframes == 2
    sampled = Mock(return_value=[batch])
    sampled.redu_stat_scanner = scanner
    bias, _ = compute_output_stats(
        sampled, 2, ["energy"], intensive=True, atom_exclude_types=[1]
    )
    np.testing.assert_allclose(bias["energy"].cpu().numpy().ravel(), [2, 0])
    with pytest.raises(RuntimeError, match="Fail to compute stat"):
        compute_output_stats(
            sampled, 2, ["energy"], intensive=True, atom_exclude_types=[0, 1]
        )


@pytest.mark.parametrize("name", ["stat.hdf5", "stat"])
def test_partial_intensive_refit_preserves_legacy_outputs(tmp_path, monkeypatch, name):
    from deepmd.pt.utils import (
        stat,
    )

    batch = {
        "find_p": 1.0,
        "find_q": 1.0,
        "natoms": torch.tensor([[2, 2, 1, 1], [1, 1, 0, 1]], device="cpu"),
        "p": torch.tensor([[2.0], [99.0]], device="cpu"),
        "q": torch.tensor([[3.0], [99.0]], device="cpu"),
    }
    monkeypatch.setattr(stat, "_full_pass_loader", lambda loader: loader)
    cache = tmp_path / name

    def fit(path, keys, excluded=(1,), *, from_sample=False):
        system = (
            dict(batch, atom_exclude_types=list(excluded)) if from_sample else batch
        )
        sample = Mock(return_value=[system])
        sample.redu_stat_scanner = ReduStatScanner(
            lambda n, keys, intensive, **kwargs: scan_redu_stats(
                [[batch]], n, keys, intensive, **kwargs
            )
        )
        bias, _ = compute_output_stats(
            sample,
            2,
            keys,
            stat_file_path=path,
            intensive=True,
            atom_exclude_types=None if from_sample else list(excluded),
        )
        return [bias[key].flatten().cpu().tolist() for key in keys]

    with open_stat_file(StatFileSpec(str(cache))) as path:
        path.mkdir(exist_ok=True, parents=True)
        for key, value in (("p", 4.0), ("q", 6.0)):
            (path / f"bias_atom_{key}").save_numpy(np.array([[value], [0.0]]))
            (path / f"std_atom_{key}").save_numpy(np.ones((2, 1)))
            (path / f"preset_bias_{key}").save_numpy(np.array([]))
        (path / "output_stat_full_scan").save_numpy(np.array([True]))
        np.testing.assert_allclose(fit(path, ["p"]), [[2, 0]])
    with open_stat_file(StatFileSpec(str(cache), "read")) as path:
        with pytest.raises(ValueError, match="recompute statistics for 'q'"):
            fit(path, ["p", "q"])
    with open_stat_file(StatFileSpec(str(cache))) as path:
        np.testing.assert_allclose(fit(path, ["p", "q"]), [[2, 0], [3, 0]])
    with open_stat_file(StatFileSpec(str(cache), "read")) as path:
        np.testing.assert_allclose(fit(path, ["p", "q"]), [[2, 0], [3, 0]])

    for excluded in ([0], [], [1], []):
        cold = fit(None, ["p"], excluded)
        with open_stat_file(StatFileSpec(str(cache), "read")) as path:
            with pytest.raises(ValueError, match="recompute statistics for 'p'"):
                fit(path, ["p"], excluded)
            np.testing.assert_allclose(fit(path, ["q"]), [[3, 0]])
        with open_stat_file(StatFileSpec(str(cache))) as path:
            np.testing.assert_allclose(fit(path, ["p"], excluded), cold)
        with open_stat_file(StatFileSpec(str(cache), "read")) as path:
            np.testing.assert_allclose(fit(path, ["p"], excluded), cold)

    with open_stat_file(StatFileSpec(str(cache))) as path:
        np.testing.assert_allclose(fit(None, ["p"], from_sample=True), [[2, 0]])
        np.testing.assert_allclose(fit(path, ["p"], from_sample=True), [[2, 0]])
    with open_stat_file(StatFileSpec(str(cache), "read")) as path:
        np.testing.assert_allclose(fit(path, ["p"]), [[2, 0]])
        with pytest.raises(ValueError, match="recompute statistics for 'p'"):
            fit(path, ["p"], [], from_sample=True)


@pytest.mark.parametrize("name", ["legacy", "legacy.h5"])
@pytest.mark.parametrize("intensive", [False, True])
def test_legacy_sampled_mask(tmp_path, name, intensive):
    from deepmd.pt.utils.stat import (
        compute_output_stats,
    )

    batch = {
        "find_p": 1.0,
        "natoms": torch.tensor([[2, 2, 1, 1], [2, 2, 2, 0]], device="cpu"),
        "p": torch.tensor([[3.0], [4.0]], device="cpu"),
        "atom_exclude_types": [1],
    }
    cache = str(tmp_path / name)

    def fit(path, excluded=()):
        bias, _ = compute_output_stats(
            [batch],
            2,
            ["p"],
            stat_file_path=path,
            intensive=intensive,
            atom_exclude_types=list(excluded),
        )
        return bias["p"].flatten().cpu().numpy()

    with open_stat_file(StatFileSpec(cache)) as path:
        path.mkdir(exist_ok=True, parents=True)
        (path / "bias_atom_p").save_numpy(np.array([[3.5], [0.0]]))
        (path / "std_atom_p").save_numpy(np.ones((2, 1)))
        (path / "preset_bias_p").save_numpy(np.array([]))
        if intensive:
            (path / "output_type_mask_p").save_numpy(np.ones(2, dtype=bool))
    with open_stat_file(StatFileSpec(cache, "read")) as path:
        with pytest.raises(ValueError, match="recompute statistics for 'p'"):
            fit(path)
    with open_stat_file(StatFileSpec(cache)) as path:
        np.testing.assert_allclose(fit(path), [4, 2] if intensive else [2, 1])
    with open_stat_file(StatFileSpec(cache, "read")) as path:
        np.testing.assert_allclose(fit(path), fit(None))

    with open_stat_file(StatFileSpec(cache)) as path:
        fit(path, [1])
    with open_stat_file(StatFileSpec(cache, "read")) as path:
        with pytest.raises(ValueError, match="recompute statistics"):
            fit(path)
    with open_stat_file(StatFileSpec(cache)) as path:
        np.testing.assert_allclose(fit(path), fit(None))


@pytest.mark.parametrize("name", ["mode", "mode.h5"])
@pytest.mark.parametrize("flag", ["distinguish", "intensive"])
def test_output_stats_fitting_mode(tmp_path, name, flag):
    from deepmd.pt.utils.stat import (
        compute_output_stats,
    )

    cache = str(tmp_path / name)
    batch = {
        "find_p": 1.0,
        "natoms": torch.tensor([[2, 2, 1, 1], [2, 2, 2, 0]], device="cpu"),
        "p": torch.tensor([[3.0], [4.0]], device="cpu"),
    }

    def fit(path, distinguish):
        bias, _ = compute_output_stats(
            [batch],
            2,
            ["p"],
            stat_file_path=path,
            atom_exclude_types=[],
            stats_distinguish_types=distinguish if flag == "distinguish" else True,
            intensive=flag == "intensive" and not distinguish,
        )
        return bias["p"].flatten().cpu().numpy()

    with open_stat_file(StatFileSpec(cache)) as path:
        np.testing.assert_allclose(fit(path, True), [2, 1])
    for mode in (False, True):
        cold = fit(None, mode)
        np.testing.assert_allclose(
            cold, [2, 1] if mode else ([4, 2] if flag == "intensive" else [1.75, 1.75])
        )
        with open_stat_file(StatFileSpec(cache, "read")) as path:
            with pytest.raises(ValueError, match="recompute statistics"):
                fit(path, mode)
        with open_stat_file(StatFileSpec(cache)) as path:
            np.testing.assert_allclose(fit(path, mode), cold)
        with open_stat_file(StatFileSpec(cache, "read")) as path:
            np.testing.assert_allclose(fit(path, mode), cold)
