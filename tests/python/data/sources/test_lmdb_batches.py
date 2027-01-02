# SPDX-License-Identifier: LGPL-3.0-or-later
from contextlib import (
    closing,
)
from pathlib import (
    Path,
)
from unittest.mock import (
    patch,
)

import lmdb
import msgpack
import numpy as np
import pytest

from deepmd.data.lmdb.batch import (
    _merge_lmdb_chunks,
    decode_lmdb_batch,
)
from deepmd.data.lmdb.fields import (
    LmdbDecodeConfig,
    decode_lmdb_frame,
)
from deepmd.data.lmdb.layout import (
    BatchLayout,
)
from deepmd.data.reading.fields import (
    DataRequirementItem,
)
from deepmd.dpmodel.definition.precision import (
    GLOBAL_ENER_FLOAT_PRECISION,
    GLOBAL_NP_FLOAT_PRECISION,
)
from deepmd.dpmodel.stats.bias import (
    compute_output_stats,
)
from deepmd.train.prepare.samples import (
    make_stat_input,
)
from deepmd.train.sampling.lmdb import (
    prefetch,
)
from deepmd.train.sampling.lmdb.plan import (
    LmdbDataReader,
)
from deepmd.train.sampling.lmdb.stream import (
    LmdbDataSystem,
)
from tests.cases.sources.lmdb import (
    _array,
    _create_lmdb,
    _create_lmdb_with_extra_keys,
    _create_lmdb_with_system_ids,
    phantom_hessians,
    water_frame,
)


def _expected_mixed_nloc_batch(indices: list[int], nlocs: list[int]) -> dict:
    """Build padded arrays from the original fixture records in draw order."""
    size, width = len(indices), max(nlocs)
    coord = np.zeros((size, width, 3), dtype=GLOBAL_NP_FLOAT_PRECISION)
    force = np.zeros_like(coord)
    atype = np.full((size, width), -1, dtype=np.int64)
    energy = np.empty((size, 1), dtype=GLOBAL_ENER_FLOAT_PRECISION)
    box = np.empty((size, 9), dtype=GLOBAL_NP_FLOAT_PRECISION)
    counts = np.empty((size, 4), dtype=np.int64)
    for row, (index, nloc) in enumerate(zip(indices, nlocs, strict=True)):
        frame = water_frame(nloc, seed=index)
        atype[row, :nloc] = np.frombuffer(frame["atom_types"]["data"], dtype=np.int64)
        coord[row, :nloc] = np.frombuffer(frame["coords"]["data"]).reshape(nloc, 3)
        force[row, :nloc] = np.frombuffer(frame["forces"]["data"]).reshape(nloc, 3)
        energy[row] = np.frombuffer(frame["energies"]["data"])
        box[row] = np.frombuffer(frame["cells"]["data"])
        counts[row] = [nloc, nloc, *np.bincount(atype[row, :nloc])]

    return {
        "atype": atype,
        "coord": coord,
        "force": force,
        "energy": energy,
        "box": box,
        "natoms": counts,
        "real_natoms_vec": counts,
        "find_energy": np.float32(1.0),
        "find_force": np.float32(1.0),
        "find_fparam": np.float32(0.0),
        "find_aparam": np.float32(0.0),
        "find_spin": np.float32(0.0),
        "find_charge_spin": np.float32(0.0),
    }


@pytest.mark.cpu_ci
def test_batch_dtype_and_field_order_are_chunk_independent(tmp_path: Path) -> None:
    path = _create_lmdb(str(tmp_path / "dtype"), nframes=2)
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        for index, dtype in enumerate((np.float32, np.float64)):
            frame = water_frame(seed=index)
            values = np.array([1.25 * (index + 1)], dtype=dtype)
            frame["custom"] = {
                "type": str(values.dtype),
                "shape": values.shape,
                "data": values.tobytes(),
            }
            if index:
                frame = dict(reversed(tuple(frame.items())))
            txn.put(f"{index:012d}".encode(), msgpack.packb(frame))

    with closing(LmdbDataReader(path, ["O", "H"])) as reader:
        serial = reader.decode_batch([0, 1])
        merged = _merge_lmdb_chunks([reader.decode_batch([i]) for i in range(2)])
        for batch in (serial, merged):
            assert batch["custom"].dtype == np.float64
            np.testing.assert_array_equal(batch["custom"], [[1.25], [2.5]])


@pytest.mark.cpu_ci
def test_parallel_batch_consistency_guards(tmp_path: Path) -> None:
    """The planned atom count and first custom field shape constrain every row."""
    path = _create_lmdb(str(tmp_path / "inconsistent"), nframes=3)
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        for index, (count, width) in enumerate(((6, 1), (7, 1), (6, 2))):
            frame = water_frame(count, seed=index)
            frame["custom"] = {
                "type": "<f8",
                "shape": (width,),
                "data": np.zeros(width).tobytes(),
            }
            txn.put(f"{index:012d}".encode(), msgpack.packb(frame))

    config = LmdbDecodeConfig(
        ntypes=2, natoms=6, type_remap=None, data_requirements={}, dataset=path
    )
    layout = BatchLayout.over(np.array([6, 6]), {}, ragged=False)
    with lmdb.open(path, readonly=True) as env, env.begin() as txn:
        for index, message in (
            (1, "the batch layout gives frame 1 6 atoms, but it holds 7"),
            (2, "changes shape within one batch"),
        ):
            with pytest.raises(ValueError, match=message):
                decode_lmdb_batch(txn, [0, index], "012d", config, layout)

        with pytest.raises(
            IndexError,
            match=r"LMDB frame 9 \(key '000000000009'\) not found in '.*inconsistent'",
        ):
            decode_lmdb_batch(txn, [0, 9], "012d", config, layout)

        # A lone custom row cannot be broadcast over a six-atom field.
        atomic = BatchLayout.over(np.array([6]), {"custom": 1}, ragged=False)
        with pytest.raises(ValueError, match=r"custom.*frame 0.*Expected 6 rows"):
            decode_lmdb_batch(txn, [0], "012d", config, atomic)


@pytest.mark.cpu_ci
def test_mixed_atom_counts(mixed_nloc_lmdb: str) -> None:
    with closing(
        LmdbDataReader(mixed_nloc_lmdb, ["O", "H"], batch_size="auto")
    ) as reader:
        np.testing.assert_array_equal(reader.frame_nlocs, [6] * 4 + [9] * 4 + [12] * 2)
        assert set(reader.nloc_groups) == {6, 9, 12}
        for index, count, size in ((0, 6, 6), (4, 9, 4), (8, 12, 3)):
            frame = reader[index]
            assert frame["coord"].shape == (count, 3)
            assert frame["atype"].shape == (count,)
            expected = [count, count, count // 3, 2 * count // 3]
            np.testing.assert_array_equal(frame["natoms"], expected)
            np.testing.assert_array_equal(frame["real_natoms_vec"], expected)
            assert reader.get_batch_size_for_nloc(count) == size


@pytest.mark.cpu_ci
def test_batches_preserve_draw_order_and_pad_only_atoms(mixed_nloc_lmdb: str) -> None:
    """Compare the assembled batch with the stored arrays in draw order."""
    for rule, indices, nlocs in (
        (2, [3, 1], [6, 6]),
        ("mix:36", [4, 0, 8], [9, 6, 12]),
    ):
        with closing(
            LmdbDataReader(mixed_nloc_lmdb, ["O", "H"], batch_size=rule)
        ) as reader:
            reader.add_data_requirements(
                [
                    DataRequirementItem("energy", 1, high_prec=True),
                    DataRequirementItem("force", 3, atomic=True),
                ]
            )
            expected = _expected_mixed_nloc_batch(indices, nlocs)
            batch = reader.decode_batch(indices)
            assert batch.keys() == expected.keys() | {"fid", "sid"}
            assert batch["sid"] == 0
            assert batch["fid"] == indices
            for key, value in expected.items():
                assert batch[key].shape == value.shape
                assert batch[key].dtype == value.dtype
                np.testing.assert_array_equal(batch[key], value, err_msg=key)


@pytest.mark.cpu_ci
def test_mixed_batch_chunks_share_the_parent_layout(tmp_path: Path) -> None:
    """The wider frame in the last chunk determines padding for all workers."""
    path = _create_lmdb_with_system_ids(
        str(tmp_path / "chunks"), [1, 1], natoms=[6, 12]
    )
    batches = []
    for ragged in (False, True):
        with closing(
            LmdbDataSystem(path, ["O", "H"], "mix:36", seed=0, num_workers=2)
        ) as data:
            data.add_data_requirements(
                [
                    DataRequirementItem("force", 3, atomic=True),
                    DataRequirementItem("energy", 1),
                    DataRequirementItem(
                        "atom_pref", 1, atomic=True, default=2.0, repeat=3
                    ),
                ]
            )
            data.use_ragged_batches(ragged)
            with patch.object(
                prefetch, "_merge_worker_chunks", wraps=prefetch._merge_worker_chunks
            ) as merge:
                batch = data.get_batch()
                assert len(merge.call_args.args[0]) == 2
            assert batch["fid"] == [0, 1]
            batches.append(batch)
            with pytest.raises(RuntimeError, match="before the first draw"):
                data.use_ragged_batches(not ragged)

    padded, flat = batches
    assert padded["coord"].shape == (2, 12, 3)
    assert padded["atom_pref"].shape == (2, 12 * 3)
    np.testing.assert_array_equal(padded["atom_pref"][0, : 6 * 3], 2.0)
    np.testing.assert_array_equal(padded["atom_pref"][0, 6 * 3 :], 0.0)
    np.testing.assert_array_equal(flat["n_node"], [6, 12])
    assert flat["coord"].shape == flat["force"].shape == (18, 3)
    assert flat["atype"].shape == (18,)
    assert (flat["atype"] >= 0).all()
    for key in ("energy", "box"):
        np.testing.assert_array_equal(flat[key], padded[key])
    for key in ("coord", "atype", "force", "atom_pref"):
        stride = 3 if key == "atom_pref" else 1
        rows = [padded[key][0, : 6 * stride], padded[key][1]]
        np.testing.assert_array_equal(flat[key], np.concatenate(rows))


@pytest.mark.cpu_ci
def test_frame_fields_of_ambiguous_shape(tmp_path: Path) -> None:
    """Frame fields may have as many components as one frame has atoms."""
    path = str(tmp_path / "ambiguous")
    nlocs = [2, 9, 2, 9, 2, 9]
    meta = {
        "nframes": len(nlocs),
        "frame_idx_fmt": "012d",
        "frame_nlocs": nlocs,
        "system_info": {"natoms": [1, 1]},
    }
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        txn.put(b"__metadata__", msgpack.packb(meta))
        for i, nloc in enumerate(nlocs):
            frame = water_frame(nloc, seed=i)
            for name, width in (("virials", 9), ("fparam", 2), ("homo_energy", 2)):
                frame[name] = {
                    "type": "<f8",
                    "shape": (width,),
                    "data": (np.arange(width, dtype=np.float64) + i).tobytes(),
                }
            if i == 1:
                del frame["energies"], frame["homo_energy"]
            txn.put(f"{i:012d}".encode(), msgpack.packb(frame))

    with closing(LmdbDataReader(path, ["O", "H"], "mix:36")) as reader:
        reader.add_data_requirements(
            [
                DataRequirementItem("energy", 1, must=True),
                DataRequirementItem("virial", 9),
                DataRequirementItem("fparam", 2),
                DataRequirementItem("force", 3, atomic=True),
            ]
        )
        # Probing strides must tolerate missing fields on an unselected row.
        assert "homo_energy" not in reader.per_atom_strides(0)
        batch = reader.decode_batch([0, 3])
        assert batch["coord"].shape == (2, 9, 3)
        for name, width in (("fparam", 2), ("virial", 9), ("homo_energy", 2)):
            values = np.arange(width)
            np.testing.assert_array_equal(batch[name], [values, values + 3])
        same = reader.decode_batch([3, 5])
        np.testing.assert_array_equal(same["homo_energy"], [[3, 4], [5, 6]])
        ragged = reader.decode_batch([0, 2], ragged=True)
        np.testing.assert_array_equal(ragged["homo_energy"], [[0, 1], [2, 3]])
        with pytest.raises(RuntimeError, match="energy"):
            reader.decode_batch([1])


@pytest.mark.cpu_ci
def test_derived_pair_margin_uses_frame_geometry(tmp_path: Path) -> None:
    """The minimum image and open-boundary distances fall on opposite sides."""
    path = _create_lmdb(str(tmp_path / "margins"), nframes=6, natoms=3)
    # The first two sites are neighbours across the 10 Å cell boundary.
    # With open boundaries the closest pair includes the third site.
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        for index in range(6):
            frame = water_frame(3, seed=index)
            x = 9.5 - index / 4
            coords = np.array([[0, 0, 0], [x, 0, 0], [0, 3, 4]], dtype=np.float64)
            frame["coords"]["data"] = coords.tobytes()
            if index == 1:
                del frame["cells"]
            elif index == 4:
                frame["cells"]["data"] = np.zeros((3, 3)).tobytes()
            if index == 0:
                frame["pair_margin"] = {
                    "type": "<f8",
                    "shape": (1,),
                    "data": np.array([99.0]).tobytes(),
                }
            txn.put(f"{index:012d}".encode(), msgpack.packb(frame))

    distances = np.array([0.5, 5.0, 1.0, 1.25, 5.0, 1.75])
    for threshold in (8.0, 1.0):
        with closing(LmdbDataReader(path, ["O", "H"], batch_size=6)) as reader:
            reader.add_data_requirements(
                [
                    DataRequirementItem(
                        "pair_margin", 1, default=threshold, source_policy="derived"
                    )
                ]
            )
            batch = reader.decode_batch(list(range(6)))
            assert batch["find_pair_margin"] == 1.0
            assert batch["pair_margin"].shape == (6, 1)
            margins = batch["pair_margin"][:, 0]
            np.testing.assert_array_equal(margins < 1.0, distances < threshold)
            if threshold == 8.0:
                np.testing.assert_array_equal(margins, distances / threshold)
            for index, distance in enumerate(distances):
                frame = reader[index]
                assert frame["find_pair_margin"] == 1.0
                np.testing.assert_array_equal(
                    frame["pair_margin"], [distance / threshold]
                )


@pytest.mark.cpu_ci
def test_pair_margin_requirement_defaults_without_atype() -> None:
    raw_frame = water_frame(natoms=6, seed=0)
    raw_frame.pop("atom_types")
    requirement = DataRequirementItem(
        "pair_margin",
        ndof=1,
        default=0.25,
        source_policy="derived",
    )
    config = LmdbDecodeConfig(
        ntypes=2,
        natoms=6,
        type_remap=None,
        data_requirements={"pair_margin": requirement},
    )

    frame = decode_lmdb_frame(
        msgpack.packb(raw_frame, use_bin_type=True),
        0,
        config,
        copy_arrays=True,
    )

    assert frame["find_pair_margin"] == np.float32(0.0)
    np.testing.assert_allclose(frame["pair_margin"], np.array([0.25]))


@pytest.mark.cpu_ci
def test_lmdb_batch_cells(tmp_path: Path) -> None:
    """Raw geometry is frame-local while model inputs need a uniform boundary."""
    path = _create_lmdb(str(tmp_path / "cells.lmdb"), nframes=2, natoms=2)
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        for index in (0, 1):
            key = format(index, "012d").encode()
            frame = msgpack.unpackb(txn.get(key), raw=False)
            frame["coords"]["data"] = np.array([[0, 0, 0], [9.9, 0, 0]]).tobytes()
            if index == 1:
                del frame["cells"], frame["forces"]
            txn.put(key, msgpack.packb(frame, use_bin_type=True))

    types = ["O", "H"]
    with closing(LmdbDataReader(path, types, batch_size=2)) as reader:
        reader.add_data_requirements(
            [
                DataRequirementItem("force", 3, atomic=True),
                DataRequirementItem(
                    "pair_margin", 1, default=1.0, source_policy="derived"
                ),
            ]
        )
        order = [1, 0, 0]
        for batch in (
            reader.decode_batch(order),
            _merge_lmdb_chunks([reader.decode_batch([1]), reader.decode_batch([0, 0])]),
        ):
            np.testing.assert_array_equal(batch["box"][0], 0)
            np.testing.assert_array_equal(batch["box"][1], reader[0]["box"])
            np.testing.assert_allclose(
                batch["pair_margin"][:, 0], [9.9, 0.1, 0.1], atol=1e-6
            )
            np.testing.assert_array_equal(batch["find_force"], [0, 1, 1])

    with closing(LmdbDataSystem(path, types, batch_size=2, num_workers=0)) as data:
        with pytest.raises(ValueError, match="periodic and nonperiodic"):
            data.get_batch()
        with pytest.raises(ValueError, match="periodic and nonperiodic"):
            next(data.iter_stat_batches(0))

    with lmdb.open(path) as env, env.begin(write=True) as txn:
        frame = msgpack.unpackb(txn.get(b"000000000000"), raw=False)
        frame["cells"]["data"] = np.zeros((3, 3)).tobytes()
        txn.put(b"000000000000", msgpack.packb(frame, use_bin_type=True))
    with closing(LmdbDataSystem(path, types, batch_size=2, num_workers=0)) as data:
        assert data.get_batch().get("box") is None
        assert next(data.iter_stat_batches(0)).get("box") is None

        def predict(
            coord: np.ndarray,
            atype: np.ndarray,
            box: np.ndarray | None,
            **kwargs: object,
        ) -> dict[str, np.ndarray]:
            assert box is None
            return {"energy": np.ones((*atype.shape, 1))}

        samples = make_stat_input(data, 1)
        bias, _ = compute_output_stats(samples, 2, "energy", model_forward=predict)
        np.testing.assert_allclose(
            bias["energy"].sum(), samples[0]["energy"].mean() - 2
        )


@pytest.mark.cpu_ci
def test_lmdb_model_conditions(tmp_path: Path) -> None:
    """Training and statistics use the same task-specific projection."""
    path = _create_lmdb_with_extra_keys(
        str(tmp_path / "conditions.lmdb"),
        nframes=2,
        extra_keys={
            "fparam": (lambda n: (2,), np.float64),
            "aparam": (lambda n: (n, 1), np.float64),
            "spin": (lambda n: (n, 3), np.float64),
            "charge_spin": (lambda n: (2,), np.float64),
        },
    )
    types = ["O", "H"]
    with closing(LmdbDataReader(path, types)) as reader:
        raw = reader.decode_batch([0, 1])
        assert {"fparam", "aparam", "spin", "charge_spin"} <= raw.keys()
    with closing(LmdbDataSystem(path, types, batch_size=2, num_workers=0)) as data:
        data.add_data_requirements([DataRequirementItem("fparam", 2)])
        stats = next(data.iter_stat_batches(0))
        train = data.get_batch()
        for batch in (train, stats):
            assert not {"aparam", "spin", "charge_spin"} & batch.keys()
            np.testing.assert_array_equal(batch["fparam"], raw["fparam"][batch["fid"]])
            for key in ("energy", "force"):
                assert key not in batch and f"find_{key}" not in batch


@pytest.mark.cpu_ci
def test_task_ignores_unrelated_observations(tmp_path: Path) -> None:
    path = _create_lmdb(str(tmp_path / "properties"), nframes=1)
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        frame = water_frame()
        frame["score"] = 0.5
        frame["energies"] = _array(np.array([1.0, 2.0]))
        txn.put(b"000000000000", msgpack.packb(frame))
    with closing(LmdbDataSystem(path, None, num_workers=0)) as data:
        data.add_data_requirements([DataRequirementItem("score", 1)])
        (stats,) = make_stat_input(data, 1)
        for batch in (stats, data.get_batch(), data.data_systems[0].get_test()):
            assert batch["score"].item() == 0.5
            assert not {"force", "energy"} & batch.keys()
    with closing(LmdbDataReader(path, None)) as reader:
        with pytest.raises(ValueError, match=r"energy.*expects shape"):
            reader.decode_batch([0])


@pytest.mark.cpu_ci
def test_optional_atom_columns_across_batches(tmp_path: Path) -> None:
    """A frame without forces cannot determine the layout of later forces."""
    path = _create_lmdb(str(tmp_path / "columns.lmdb"), nframes=3, natoms=5)
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        for i, nloc in enumerate((5, 2, 3)):
            frame = water_frame(nloc, seed=i)
            if i == 0:
                del frame["forces"]
            else:
                frame["custom"] = frame["forces"]
                frame["atom_types"]["shape"] = (1, nloc)
            txn.put(format(i, "012d").encode(), msgpack.packb(frame, use_bin_type=True))

    types = ["O", "H"]
    with closing(LmdbDataReader(path, types)) as reader:
        assert "force" not in reader.decode_batch([0])
        raw = {
            i: np.frombuffer(
                water_frame(nloc, i)["forces"]["data"], dtype=np.float64
            ).reshape(nloc, 3)
            for i, nloc in ((1, 2), (2, 3))
        }
        forces = {
            i: values.astype(GLOBAL_NP_FLOAT_PRECISION) for i, values in raw.items()
        }
        padded = reader.decode_batch([2, 1])
        np.testing.assert_array_equal(padded["force"][0], forces[2], strict=True)
        np.testing.assert_array_equal(padded["force"][1, :2], forces[1])
        np.testing.assert_array_equal(padded["force"][1, 2], 0)
        np.testing.assert_array_equal(padded["custom"][0], raw[2], strict=True)
        np.testing.assert_array_equal(padded["custom"][1, :2], raw[1], strict=True)
        np.testing.assert_array_equal(padded["custom"][1, 2], 0)
    with closing(LmdbDataReader(path, types)) as reader:
        visits = []

        def observe(frame: dict, index: int) -> dict:
            visits.append(index)
            return frame

        reader.set_frame_transform(observe)
        first = reader.decode_batch([2, 1], ragged=True)
        assert visits == [2, 1]
        np.testing.assert_array_equal(
            first["custom"], np.concatenate([raw[2], raw[1]]), strict=True
        )

    for workers in (0, 2):
        with closing(
            LmdbDataSystem(path, types, batch_size="mix:5", seed=1, num_workers=workers)
        ) as data:
            data.add_data_requirements(
                [
                    DataRequirementItem("energy", 1),
                    DataRequirementItem("force", 3, atomic=True),
                ]
            )
            data.use_ragged_batches(True)
            assert not next(data.iter_stat_batches(2))["find_force"]
            batches = [data.get_batch() for _ in range(data.nbatches[0])]
            pair = next(batch for batch in batches if len(batch["fid"]) == 2)
            np.testing.assert_array_equal(
                pair["force"], np.concatenate([forces[i] for i in pair["fid"]])
            )


@pytest.mark.cpu_ci
def test_hessians_with_inactive_slots(tmp_path: Path) -> None:
    path = phantom_hessians(tmp_path)
    with closing(
        LmdbDataSystem(path, ["O", "H"], batch_size="mix:120", num_workers=0)
    ) as ordinary:
        ordinary.add_data_requirements([DataRequirementItem("force", 3, atomic=True)])
        ordinary.use_ragged_batches(True)
        batch = ordinary.get_batch()
        assert (batch["atype"] >= 0).all() and "hessian" not in batch
        assert "atom_energy" not in next(ordinary.iter_stat_batches(0))

    with closing(
        LmdbDataSystem(path, ["O", "H"], batch_size="mix:120", num_workers=2)
    ) as data:
        data.add_data_requirements(
            [DataRequirementItem("hessian", 1, must=True, special_shape="hessian")]
        )
        batch = data.get_batch()
        width = 3 * batch["atype"].shape[1]
        for types, flat in zip(batch["atype"], batch["hessian"], strict=True):
            keep = np.repeat(types >= 0, 3)
            d = int(keep.sum())
            expected = np.zeros((width, width))
            expected[np.ix_(keep, keep)] = np.arange(d * d).reshape(d, d)
            np.testing.assert_array_equal(flat.reshape(width, width), expected)
