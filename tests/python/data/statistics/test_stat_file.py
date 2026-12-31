# SPDX-License-Identifier: LGPL-3.0-or-later
from pathlib import (
    Path,
)
from typing import (
    Any,
)
from unittest.mock import (
    Mock,
)

import h5py
import numpy as np
import pytest

from deepmd.config.factory import (
    get_model,
)
from deepmd.dpmodel.stats.bias import (
    compute_output_stats,
)
from deepmd.dpmodel.stats.cache import (
    StatFileSpec,
    load_required_items,
    open_stat_file,
    stat_file_specs_by_task,
)
from deepmd.dpmodel.stats.samples import (
    StatSampler,
)
from deepmd.files.paths import (
    DPH5Path,
    DPPath,
)

from ....cases.models.energy import (
    energy_model_params,
)
from ...support.stat_file import (
    assert_energy_stat_cache_hit,
    assert_energy_stat_cache_round_trip,
    energy_stat_sample,
)


@pytest.mark.parametrize("mode", ["read", "invalid"])
def test_stat_file_spec_rejects_invalid_disabled_mode(mode: str) -> None:
    with pytest.raises(ValueError):
        StatFileSpec(None, mode)  # type: ignore[arg-type]


def test_stat_file_spec_rejects_empty_path() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        StatFileSpec("  ")


def test_disabled_stat_file_yields_none() -> None:
    with open_stat_file(StatFileSpec(None)) as path:
        assert path is None


def test_hdf5_handle_is_scoped(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "stat.hdf5"
    with open_stat_file(StatFileSpec(str(target))) as path:
        assert path is not None
        value = path / "value"
        value.save_numpy(np.array([1.0]))
        assert value.load_numpy().tolist() == [1.0]

    with pytest.raises(RuntimeError, match="closed"):
        value.load_numpy()
    with h5py.File(target, "r+") as file:
        assert file["value"][:].tolist() == [1.0]


def test_hdf5_handle_closes_after_exception(tmp_path: Path) -> None:
    target = tmp_path / "stat.hdf5"
    path = None
    with pytest.raises(RuntimeError, match="statistics failed"):
        with open_stat_file(StatFileSpec(str(target))) as path:
            assert path is not None
            (path / "value").save_numpy(np.array([1.0]))
            raise RuntimeError("statistics failed")

    assert path is not None
    with pytest.raises(RuntimeError, match="closed"):
        (path / "value").load_numpy()


def test_complete_update_cache_remains_byte_identical(tmp_path: Path) -> None:
    target = tmp_path / "stat.hdf5"
    with h5py.File(target, "w") as file:
        file.create_dataset("value", data=[1.0])
    original = target.read_bytes()

    with open_stat_file(StatFileSpec(str(target))) as path:
        assert path is not None
        assert (path / "value").load_numpy().tolist() == [1.0]

    assert target.read_bytes() == original


def test_existing_update_cache_promotes_on_first_write(tmp_path: Path) -> None:
    target = tmp_path / "stat.hdf5"
    with h5py.File(target, "w") as file:
        file.create_dataset("existing", data=[1.0])

    with open_stat_file(StatFileSpec(str(target))) as path:
        assert path is not None
        (path / "added").save_numpy(np.array([2.0]))

    with h5py.File(target, "r") as file:
        assert file["existing"][:].tolist() == [1.0]
        assert file["added"][:].tolist() == [2.0]


def test_dpmodel_energy_cache_round_trip_uses_fitting_outputs_only(
    tmp_path: Path,
) -> None:
    assert_energy_stat_cache_round_trip(
        lambda: get_model(energy_model_params()),
        tmp_path / "stat.hdf5",
    )


def test_read_mode_rejects_writes(tmp_path: Path) -> None:
    target = tmp_path / "stat.hdf5"
    with h5py.File(target, "w"):
        pass

    with open_stat_file(StatFileSpec(str(target), "read")) as path:
        assert path is not None
        with pytest.raises(ValueError, match="read-only"):
            (path / "value").save_numpy(np.array([1.0]))
        with pytest.raises(ValueError, match="read-only"):
            path.mkdir(exist_ok=True)


def test_directory_cache_uses_same_scope_interface(tmp_path: Path) -> None:
    target = tmp_path / "stat"
    with open_stat_file(StatFileSpec(str(target))) as path:
        assert path is not None
        path.mkdir(parents=True, exist_ok=True)
        (path / "value").save_numpy(np.array([1.0]))

    with open_stat_file(StatFileSpec(str(target), "read")) as path:
        assert path is not None
        assert (path / "value").load_numpy().tolist() == [1.0]


def test_multi_task_cache_paths_must_be_distinct(tmp_path: Path) -> None:
    target = str(tmp_path / "stat.hdf5")
    alias = str(tmp_path / "nested" / ".." / "stat.hdf5")
    assert alias != target and Path(alias).resolve() == Path(target)
    specs = {
        "task/one": StatFileSpec(target),
        "task_two": StatFileSpec(alias),
    }

    with pytest.raises(ValueError, match="distinct statistics-cache path"):
        stat_file_specs_by_task(specs, ["task/one", "task_two"])

    Path(target).touch()
    link = tmp_path / "other.hdf5"
    link.hardlink_to(target)
    specs["task_two"] = StatFileSpec(str(link))
    with pytest.raises(ValueError, match="distinct statistics-cache path"):
        stat_file_specs_by_task(specs, ["task/one", "task_two"])


def test_stat_file_specs_are_normalized_by_task() -> None:
    disabled = stat_file_specs_by_task(None, ["one", "two"])
    assert disabled == {"one": StatFileSpec(None), "two": StatFileSpec(None)}

    configured = {
        "one": StatFileSpec("one.hdf5"),
        "two": StatFileSpec("two.hdf5", "read"),
    }
    assert stat_file_specs_by_task(configured, ["one", "two"]) == configured
    with pytest.raises(TypeError, match="Multi-task"):
        stat_file_specs_by_task(StatFileSpec("shared.hdf5"), ["one", "two"])


def test_read_mode_reports_all_missing_required_items(tmp_path: Path) -> None:
    target = tmp_path / "stat.hdf5"
    with h5py.File(target, "w") as file:
        file.create_dataset("present", data=[1.0])

    with open_stat_file(StatFileSpec(str(target), "read")) as path:
        assert path is not None
        with pytest.raises(FileNotFoundError) as error:
            load_required_items(path, ["missing_one", "present", "missing_two"])

    message = str(error.value)
    assert "'missing_one'" in message
    assert "'missing_two'" in message


def test_update_mode_recomputes_partial_output_group(tmp_path: Path) -> None:
    target = tmp_path / "stat.hdf5"
    sampled = energy_stat_sample()
    sampled[0]["property"] = np.array([[1.0], [3.0]], dtype=np.float64)
    sampled[0]["find_property"] = np.float32(1.0)

    with open_stat_file(StatFileSpec(str(target))) as path:
        assert path is not None
        compute_output_stats(sampled, 2, "energy", path)
        sampler = StatSampler(
            lambda: sampled, label_keys=frozenset({"energy", "property"})
        )
        expected = compute_output_stats(sampler, 2, ["energy", "property"], path)
        np.testing.assert_array_equal(expected[0]["property"], [[0.5], [1.5]])

    with h5py.File(target, "r+") as file:
        del file["std_atom_property"]
        for name in ("bias_atom_energy", "std_atom_energy", "bias_atom_property"):
            file[name][...] = 100.0

    with open_stat_file(StatFileSpec(str(target))) as path:
        sampler = Mock(return_value=sampled)

        bias, std = compute_output_stats(
            sampler,
            ntypes=2,
            keys=["energy", "property"],
            stat_file_path=path,
            atom_exclude_types=[],
        )

        sampler.assert_called_once_with()
        assert set(bias) == {"energy", "property"}
        assert set(std) == {"energy", "property"}

    with h5py.File(target, "r") as file:
        for prefix, actual, fitted in zip(
            ("bias", "std"), (bias, std), expected, strict=True
        ):
            for key in ("energy", "property"):
                np.testing.assert_array_equal(actual[key], fitted[key])
                np.testing.assert_array_equal(
                    file[f"{prefix}_atom_{key}"][:], fitted[key]
                )


def test_update_mode_replaces_orphaned_output_pair(tmp_path: Path) -> None:
    target = tmp_path / "stat.hdf5"
    with h5py.File(target, "w") as file:
        file.create_dataset("bias_atom_property", data=np.zeros((2, 1)))

    sampler = Mock(return_value=energy_stat_sample())
    with open_stat_file(StatFileSpec(str(target))) as path:
        assert path is not None
        bias, std = compute_output_stats(
            sampler,
            ntypes=2,
            keys=["energy", "property"],
            stat_file_path=path,
            atom_exclude_types=[],
        )

    sampler.assert_called_once_with()
    assert set(bias) == {"energy"}
    assert set(std) == {"energy"}
    with h5py.File(target, "r") as file:
        assert "bias_atom_property" not in file
    original = target.read_bytes()

    sampler.reset_mock(side_effect=True)
    sampler.side_effect = AssertionError(
        "A complete update cache must not sample data."
    )
    with open_stat_file(StatFileSpec(str(target))) as path:
        assert path is not None
        bias, std = compute_output_stats(
            sampler,
            ntypes=2,
            keys=["energy", "property"],
            stat_file_path=path,
            atom_exclude_types=[],
        )

    sampler.assert_not_called()
    assert set(bias) == {"energy"}
    assert set(std) == {"energy"}
    assert target.read_bytes() == original


@pytest.mark.parametrize("field", ["std_atom_energy", "preset_bias_energy"])
def test_interrupted_output_write_requires_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    target = str(tmp_path / "stat.hdf5")
    sampled = energy_stat_sample()
    preset = {"energy": [None, [1.0]]}
    create_dataset = h5py.Group.create_dataset

    def interrupted_write(group: h5py.Group, name: str, **kwargs: Any) -> h5py.Dataset:
        if name.endswith(field):
            raise OSError("output write interrupted")
        return create_dataset(group, name, **kwargs)

    with open_stat_file(StatFileSpec(target)) as path:
        with monkeypatch.context() as patch:
            patch.setattr(h5py.Group, "create_dataset", interrupted_write)
            with pytest.raises(OSError, match="output write interrupted"):
                compute_output_stats(sampled, 2, ["energy"], path, preset_bias=preset)
    with open_stat_file(StatFileSpec(target, "read")) as path:
        with pytest.raises(FileNotFoundError, match=r"incomplete.*transaction"):
            compute_output_stats(
                lambda: pytest.fail("An incomplete read-only cache must not sample"),
                2,
                ["energy"],
                path,
                preset_bias=preset,
                atom_exclude_types=[],
            )
    with open_stat_file(StatFileSpec(target)) as path:
        sampler = Mock(return_value=sampled)
        actual = compute_output_stats(
            sampler, 2, ["energy"], path, preset_bias=preset, atom_exclude_types=[]
        )
        sampler.assert_called_once_with()
        expected = compute_output_stats(sampled, 2, ["energy"], preset_bias=preset)
        for reference, result in zip(expected, actual, strict=True):
            np.testing.assert_array_equal(result["energy"], reference["energy"])
    with open_stat_file(StatFileSpec(target, "read")) as path:
        restored = compute_output_stats(
            lambda: pytest.fail("A repaired cache must not sample"),
            2,
            ["energy"],
            path,
            preset_bias=preset,
            atom_exclude_types=[],
        )
        for reference, result in zip(expected, restored, strict=True):
            np.testing.assert_array_equal(result["energy"], reference["energy"])


@pytest.mark.parametrize("filename", ["stats", "stats.hdf5"])
def test_output_cache_fit_settings(tmp_path: Path, filename: str) -> None:
    """A rank cutoff of 0.3 retains only the common-composition mode."""
    target = str(tmp_path / filename)
    sampled = [
        {
            "natoms": np.array([[5, 5, 3, 2], [5, 5, 2, 3]]),
            "energy": np.array([[7.0], [8.0]]),
            "find_energy": True,
        }
    ]
    with open_stat_file(StatFileSpec(target)) as path:
        bias, _ = compute_output_stats(sampled, 2, "energy", path)
        np.testing.assert_allclose(bias["energy"], [[1], [2]])
    for intensive, excluded, cutoff, reason, expected in (
        (False, [], 0.3, "rcond", [[1.5], [1.5]]),
        (False, [], None, "rcond", [[1], [2]]),
        (True, [], None, "fitting mode", [[5], [10]]),
        (True, [1], None, "type mask", [[7.5], [0]]),
    ):
        options = {
            "intensive": intensive,
            "atom_exclude_types": excluded,
            "rcond": cutoff,
        }
        cached = Mock(side_effect=AssertionError("Unexpected sampling"))
        with open_stat_file(StatFileSpec(target, "read")) as path:
            with pytest.raises(ValueError, match=reason):
                compute_output_stats(cached, 2, "energy", path, **options)
        with open_stat_file(StatFileSpec(target)) as path:
            bias, _ = compute_output_stats(sampled, 2, "energy", path, **options)
            np.testing.assert_allclose(bias["energy"], expected)
        with open_stat_file(StatFileSpec(target, "read")) as path:
            bias, _ = compute_output_stats(cached, 2, "energy", path, **options)
            np.testing.assert_allclose(bias["energy"], expected)


def test_signed_energy_calibration(tmp_path: Path) -> None:
    """One composition separates two biases through signed observations."""
    sample = {
        "atype": np.tile([0, 1, 2, -1], (3, 1)),
        "natoms": np.tile([4, 4, 1, 1, 1], (3, 1)),
        "coord": np.zeros((3, 4, 3)),
        "energy": np.array([[2.0], [-5.0], [4.0]]),
        "find_energy": True,
        "atom_ener_coeff": np.array(
            [[1, -1, np.nan, np.nan], [-2, 1, np.nan, np.nan], [1, 1, np.nan, np.nan]]
        ),
    }

    def predict(*args: Any, **kwargs: Any) -> dict[str, np.ndarray]:
        return {"energy": np.tile([0.5, 2, np.nan, np.nan], (3, 1))[..., None]}

    labels = frozenset({"energy"})
    ordinary = StatSampler(lambda: [sample], label_keys=labels)
    signed = StatSampler(lambda: [sample], label_keys=labels | {"atom_ener_coeff"})
    path = DPPath(str(tmp_path), "a")
    bias, _ = compute_output_stats(ordinary, 3, "energy", path, atom_exclude_types=[2])
    np.testing.assert_allclose(bias["energy"][:, 0], [1 / 6, 1 / 6, 0])
    bias, scale = compute_output_stats(
        signed, 3, "energy", path, atom_exclude_types=[2]
    )
    np.testing.assert_allclose(bias["energy"][:, 0], [3, 1, 0])
    np.testing.assert_array_equal(scale["energy"], 0)
    correction, _ = compute_output_stats(
        signed, 3, "energy", model_forward=predict, atom_exclude_types=[2]
    )
    np.testing.assert_allclose(correction["energy"][:, 0], [2.5, -1, 0])


def test_read_mode_rejects_entirely_missing_output_pair(tmp_path: Path) -> None:
    target = tmp_path / "stat.hdf5"
    with open_stat_file(StatFileSpec(str(target))) as path:
        compute_output_stats(energy_stat_sample(), 2, "energy", path)

    sampler = Mock()
    with open_stat_file(StatFileSpec(str(target), "read")) as path:
        assert path is not None
        with pytest.raises(FileNotFoundError, match="bias_atom_property"):
            compute_output_stats(
                sampler,
                ntypes=2,
                keys=["energy", "property"],
                stat_file_path=path,
                atom_exclude_types=[],
            )

    sampler.assert_not_called()


@pytest.mark.parametrize("suffix", [".hdf5", ""])  # HDF5 vs directory cache
def test_output_stats_presets_respect_output_and_read_mode(
    tmp_path: Path, suffix: str
) -> None:
    target = str(tmp_path / f"stat{suffix}")
    sampled = energy_stat_sample()
    sampled[0]["property"] = np.array([[1.0], [3.0]], dtype=np.float64)
    sampled[0]["find_property"] = np.float32(1.0)
    preset = {"energy": [None, [1.0]], "property": [[2.0], None]}
    with open_stat_file(StatFileSpec(target)) as path:
        expected, _ = compute_output_stats(
            sampled, 2, ["energy", "property"], path, preset_bias=preset
        )
    changed = {**preset, "energy": [None, [2.0]]}
    no_sampling = Mock(side_effect=AssertionError("A cache hit must not sample data"))
    with open_stat_file(StatFileSpec(target, "read")) as path:
        actual, _ = compute_output_stats(
            no_sampling,
            2,
            ["property"],
            path,
            preset_bias=changed,
            atom_exclude_types=[],
        )
        np.testing.assert_array_equal(actual["property"], expected["property"])
        with pytest.raises(ValueError, match=r"different preset.*energy"):
            compute_output_stats(
                no_sampling,
                2,
                ["energy"],
                path,
                preset_bias=changed,
                atom_exclude_types=[],
            )
    no_sampling.assert_not_called()

    with open_stat_file(StatFileSpec(target)) as path:
        sampler = Mock(return_value=sampled)
        actual, _ = compute_output_stats(
            sampler, 2, ["energy"], path, preset_bias=changed, atom_exclude_types=[]
        )
        sampler.assert_called_once_with()
        fresh, _ = compute_output_stats(sampled, 2, ["energy"], preset_bias=changed)
        np.testing.assert_allclose(actual["energy"], fresh["energy"])
    with open_stat_file(StatFileSpec(target, "read")) as path:
        actual, _ = compute_output_stats(
            no_sampling,
            2,
            ["property"],
            path,
            preset_bias=preset,
            atom_exclude_types=[],
        )
        np.testing.assert_array_equal(actual["property"], expected["property"])
        restored, _ = compute_output_stats(
            no_sampling,
            2,
            ["energy"],
            path,
            preset_bias={"energy": [None, 2.0]},
            atom_exclude_types=[],
        )
        np.testing.assert_array_equal(restored["energy"], fresh["energy"])


@pytest.mark.parametrize("suffix", [".hdf5", ""])  # HDF5 vs directory cache
def test_output_stats_without_preset_record_require_recomputation(
    tmp_path: Path, suffix: str
) -> None:
    target = str(tmp_path / f"stat{suffix}")
    with open_stat_file(StatFileSpec(target)) as path:
        (path / "bias_atom_energy").save_numpy(np.full((2, 1), 100.0))
        (path / "std_atom_energy").save_numpy(np.ones((2, 1)))
    with open_stat_file(StatFileSpec(target, "read")) as path:
        with pytest.raises(FileNotFoundError, match="preset_bias_energy"):
            compute_output_stats(
                lambda: pytest.fail("A read-only cache miss must not sample data"),
                2,
                ["energy"],
                path,
                atom_exclude_types=[],
            )
    sampled = energy_stat_sample()
    expected = compute_output_stats(sampled, 2, ["energy"])
    with open_stat_file(StatFileSpec(target)) as path:
        sampler = Mock(return_value=sampled)
        actual = compute_output_stats(
            sampler, 2, ["energy"], path, atom_exclude_types=[]
        )
        sampler.assert_called_once_with()
        for reference, result in zip(expected, actual, strict=True):
            np.testing.assert_array_equal(result["energy"], reference["energy"])


def test_update_mode_recomputes_partial_descriptor_group(tmp_path: Path) -> None:
    target = tmp_path / "stat.hdf5"
    with open_stat_file(StatFileSpec(str(target))) as path:
        assert path is not None
        get_model(energy_model_params()).compute_or_load_stat(energy_stat_sample, path)

    with h5py.File(target, "r+") as file:
        (dataset,) = (
            item["r_0"]
            for item in file["O H"].values()
            if isinstance(item, h5py.Group) and "r_0" in item
        )
        name, expected = dataset.name, dataset[...]
        del file[name]

    read_sampler = Mock()
    with open_stat_file(StatFileSpec(str(target), "read")) as path:
        assert path is not None
        with pytest.raises(FileNotFoundError, match="'r_0'"):
            get_model(energy_model_params()).compute_or_load_stat(read_sampler, path)
    read_sampler.assert_not_called()

    sampler = Mock(return_value=energy_stat_sample())
    with open_stat_file(StatFileSpec(str(target))) as path:
        assert path is not None
        get_model(energy_model_params()).compute_or_load_stat(sampler, path)

    sampler.assert_called_once_with()
    with h5py.File(target, "r") as file:
        np.testing.assert_array_equal(file[name][...], expected)


def test_dppath_and_scoped_hdf5_caches_are_interoperable(tmp_path: Path) -> None:
    direct_file = tmp_path / "direct.hdf5"
    scoped_file = tmp_path / "scoped.hdf5"
    with h5py.File(direct_file, "w"):
        pass

    direct_path = DPPath(str(direct_file), "a")
    assert isinstance(direct_path, DPH5Path)
    direct_handle = direct_path.root
    try:
        fitted = get_model(energy_model_params())
        fitted.compute_or_load_stat(energy_stat_sample, direct_path)
    finally:
        direct_handle.close()

    with open_stat_file(StatFileSpec(str(scoped_file))) as scoped_path:
        assert scoped_path is not None
        get_model(energy_model_params()).compute_or_load_stat(
            energy_stat_sample,
            scoped_path,
        )

    def read_layout(
        path: Path,
    ) -> tuple[set[str], dict[str, tuple[np.dtype, tuple[int, ...], np.ndarray]]]:
        groups: set[str] = set()
        datasets: dict[str, tuple[np.dtype, tuple[int, ...], np.ndarray]] = {}
        with h5py.File(path, "r") as file:

            def collect(name: str, item: h5py.Group | h5py.Dataset) -> None:
                if isinstance(item, h5py.Group):
                    groups.add(name)
                else:
                    datasets[name] = (item.dtype, item.shape, item[:])

            file.visititems(collect)
        return groups, datasets

    direct_groups, direct_datasets = read_layout(direct_file)
    scoped_groups, scoped_datasets = read_layout(scoped_file)
    assert scoped_groups == direct_groups
    assert scoped_datasets.keys() == direct_datasets.keys()
    for name, (direct_dtype, direct_shape, direct_value) in direct_datasets.items():
        scoped_dtype, scoped_shape, scoped_value = scoped_datasets[name]
        assert scoped_dtype == direct_dtype
        assert scoped_shape == direct_shape
        np.testing.assert_array_equal(scoped_value, direct_value)

    assert_energy_stat_cache_hit(
        lambda: get_model(energy_model_params()), direct_file, fitted
    )
