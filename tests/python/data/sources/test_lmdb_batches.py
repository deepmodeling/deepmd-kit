# SPDX-License-Identifier: LGPL-3.0-or-later
"""LMDB batch shapes, field precision, padding and derived distances."""

from contextlib import (
    closing,
)
from pathlib import (
    Path,
)
from unittest import (
    mock,
)

import lmdb
import msgpack
import numpy as np
import pytest

from deepmd.data.fields import (
    DataRequirementItem,
)
from deepmd.data.lmdb import legacy as scalar_plans
from deepmd.data.lmdb.batch import (
    _merge_lmdb_chunks,
    collate_lmdb_frames,
    decode_lmdb_batch,
)
from deepmd.data.lmdb.fields import (
    LmdbDecodeConfig,
    decode_lmdb_frame,
)
from deepmd.data.lmdb.layout import (
    resolve_per_atom_keys,
)
from deepmd.data.lmdb.reader import (
    LmdbDataReader,
)
from deepmd.data.lmdb.sampling import (
    collect_lmdb_sampling_groups,
)
from deepmd.dpmodel.precision import (
    GLOBAL_ENER_FLOAT_PRECISION,
    GLOBAL_NP_FLOAT_PRECISION,
)

from ....cases.data.lmdb import (
    _create_lmdb,
    _create_mixed_nloc_lmdb,
    _make_frame,
)


def test_batch_dtype_and_field_order_are_chunk_independent(tmp_path: Path) -> None:
    path = _create_lmdb(str(tmp_path / "dtype"), nframes=2)
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        for index, dtype in enumerate((np.float32, np.float64)):
            frame = _make_frame(seed=index)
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


def test_parallel_batch_consistency_guards(tmp_path: Path) -> None:
    """The first record fixes the atom count and field shapes for one chunk."""
    path = _create_lmdb(str(tmp_path / "inconsistent"), nframes=3)
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        for index, (count, width) in enumerate(((6, 1), (7, 1), (6, 2))):
            frame = _make_frame(count, seed=index)
            frame["custom"] = {
                "type": "<f8",
                "shape": (width,),
                "data": np.zeros(width).tobytes(),
            }
            txn.put(f"{index:012d}".encode(), msgpack.packb(frame))

    config = LmdbDecodeConfig(ntypes=2, natoms=6, type_remap=None, data_requirements={})
    with lmdb.open(path, readonly=True) as env, env.begin() as txn:
        for index, message in (
            (1, "the batch layout gives frame 1 6 atoms, but it holds 7"),
            (2, "changes shape within one batch"),
        ):
            with pytest.raises(ValueError, match=message):
                decode_lmdb_batch(txn, [0, index], "012d", config)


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
        frame = _make_frame(nloc, seed=index)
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
        "sid": np.array([0], dtype=np.int64),
    }


@pytest.fixture(scope="module")
def mixed(tmp_path_factory: pytest.TempPathFactory) -> str:
    return _create_mixed_nloc_lmdb(str(tmp_path_factory.mktemp("batches") / "mixed"))


def test_mixed_atom_counts(mixed: str) -> None:
    with closing(LmdbDataReader(mixed, ["O", "H"], batch_size="auto")) as reader:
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


def test_batches_preserve_draw_order_and_pad_only_atoms(mixed: str) -> None:
    """Compare both assembly paths with the stored arrays in draw order."""
    for rule, indices, nlocs in (
        (2, [3, 1], [6, 6]),
        ("mix:36", [4, 0, 8], [9, 6, 12]),
    ):
        with closing(LmdbDataReader(mixed, ["O", "H"], batch_size=rule)) as reader:
            reader.add_data_requirement(
                [
                    DataRequirementItem("energy", 1, high_prec=True),
                    DataRequirementItem("force", 3, atomic=True),
                ]
            )
            frames = [reader[index] for index in indices]
            per_atom_keys = (
                resolve_per_atom_keys(frames[0], reader.decode_config)
                if reader.mixed_nloc
                else frozenset()
            )
            expected = _expected_mixed_nloc_batch(indices, nlocs)
            for batch in (
                reader.decode_batch(indices),
                collate_lmdb_frames(frames, per_atom_keys),
            ):
                assert batch.keys() == expected.keys() | {"fid"}
                assert batch["fid"] == indices
                for key, value in expected.items():
                    assert batch[key].shape == value.shape
                    assert batch[key].dtype == value.dtype
                    np.testing.assert_array_equal(batch[key], value, err_msg=key)


def test_mixed_batch_chunks_share_the_parent_layout(mixed: str) -> None:
    """The wider frame in the last chunk determines padding for all workers."""
    indices = [0, 8]
    with closing(LmdbDataReader(mixed, ["O", "H"], "mix:36")) as reader:
        reader.add_data_requirement(
            [
                DataRequirementItem("force", 3, atomic=True),
                DataRequirementItem("energy", 1),
                DataRequirementItem("atom_pref", 1, atomic=True, default=2.0, repeat=3),
            ]
        )
        batches = []
        for ragged in (False, True):
            reader.use_ragged_batches(ragged)
            layout = reader.batch_layout(indices)
            chunks = [
                decode_lmdb_batch(
                    reader._transaction(),
                    [key],
                    reader.frame_format,
                    reader.decode_config,
                    layout.chunk(position, position + 1),
                )
                for position, key in enumerate(reader.original_keys(indices))
            ]
            merged = _merge_lmdb_chunks(chunks)
            batch = reader.decode_batch(indices)
            assert merged.keys() == batch.keys()
            for field, value in batch.items():
                np.testing.assert_array_equal(merged[field], value, err_msg=field)
            batches.append(batch)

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
            frame = _make_frame(nloc, seed=i)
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
        reader.add_data_requirement(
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


def test_derived_pair_margin_uses_frame_geometry(tmp_path: Path) -> None:
    """The minimum image and open-boundary distances fall on opposite sides."""
    path = _create_lmdb(str(tmp_path / "margins"), nframes=6, natoms=3)
    # The first two sites are neighbours across the 10 Å cell boundary.
    # With open boundaries the closest pair includes the third site.
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        for index in range(6):
            frame = _make_frame(3, seed=index)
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
            reader.add_data_requirement(
                [
                    DataRequirementItem(
                        "pair_margin", 1, default=threshold, source_policy="derived"
                    )
                ]
            )
            with mock.patch.object(
                scalar_plans, "_raw_frame_availability", side_effect=AssertionError
            ):
                assert len(collect_lmdb_sampling_groups(reader)) == 1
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


def test_pair_margin_requirement_defaults_without_atype() -> None:
    raw_frame = _make_frame(natoms=6, seed=0)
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
