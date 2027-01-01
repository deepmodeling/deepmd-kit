# SPDX-License-Identifier: LGPL-3.0-or-later
"""The Uni-Mol to deepmd data conversion."""

import os
import pickle
import tempfile
import unittest
from contextlib import (
    closing,
)
from pathlib import (
    Path,
)

import lmdb
import msgpack
import numpy as np
import pytest

from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.descriptor.unimol.vocabulary import (
    UNIMOL_ELEMENTS,
    unimol_vocabulary,
)
from deepmd.integrations.unimol.conversion import (
    convert_unimol_lmdb,
    read_unimol_lmdb,
)
from deepmd.train.loss.supervision.definition import (
    build_loss,
)
from deepmd.train.loss.unimol.corruption import (
    UniMolFrameTransform,
)
from deepmd.train.sampling.lmdb.plan import (
    LmdbDataReader,
)

pytestmark = pytest.mark.cpu_ci


def _write_unimol_lmdb(path: str, molecules: list[dict]) -> None:
    """Write one pickled record per molecule in the upstream layout."""
    with (
        lmdb.open(path, subdir=False, map_size=1 << 24) as env,
        env.begin(write=True) as txn,
    ):
        for i, mol in enumerate(molecules):
            txn.put(f"{i}".encode(), pickle.dumps(mol))


class TestUniMolDataConversion(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = temp.name
        rng = np.random.default_rng(0)
        # Three selected atoms make both movement and redraw observable.
        big = ["C", "N", "O", "H", "C", "C", "N", "O", "H", "H", "C", "F", "S", "C"]
        self.molecules = [
            {
                "atoms": big,
                "coordinates": [
                    rng.normal(size=(len(big), 3)).astype(np.float32) * 2.0
                    for _ in range(3)
                ],
                "smi": "CNO",
            },
            {
                "atoms": ["C", "C", "H"],
                "coordinates": [
                    rng.normal(size=(3, 3)).astype(np.float32) for _ in range(2)
                ],
                "smi": "CC",
            },
            # A single atom cannot be told apart from padding downstream, and an
            # unmapped element would silently become [UNK]; both are skipped.
            {
                "atoms": ["C"],
                "coordinates": [rng.normal(size=(1, 3)).astype(np.float32)],
                "smi": "C",
            },
            {
                "atoms": ["C", "Xx"],
                "coordinates": [rng.normal(size=(2, 3)).astype(np.float32)],
                "smi": "C",
            },
        ]
        self.src = os.path.join(self.tmp, "mol.lmdb")
        _write_unimol_lmdb(self.src, self.molecules)

    def test_reader_streams_the_upstream_layout(self) -> None:
        records = list(read_unimol_lmdb(self.src))
        self.assertEqual(len(records), len(self.molecules))
        key, molecule = records[0]
        self.assertEqual(key, b"0")
        self.assertEqual(molecule["atoms"], self.molecules[0]["atoms"])
        self.assertEqual(len(molecule["coordinates"]), 3)

    def test_conversion_round_trips_through_the_deepmd_reader(self) -> None:
        dst = os.path.join(self.tmp, "converted")
        counts = self._convert(dst)
        # One frame per conformer, and the two unusable records are skipped.
        self.assertEqual(counts["frames"], 5)
        self.assertEqual(counts["molecules"], 2)
        self.assertEqual(counts["cropped"], 0)
        self.assertEqual(counts["skipped"], 2)

        with closing(LmdbDataReader(dst, list(UNIMOL_ELEMENTS))) as reader:
            self.assertEqual(len(reader), 5)
            np.testing.assert_array_equal(reader.frame_system_ids, [0, 0, 0, 1, 1])
            index = 0
            for molecule in self.molecules[:2]:
                for coord in molecule["coordinates"]:
                    frame = reader[index]
                    symbols = [UNIMOL_ELEMENTS[i] for i in frame["atype"]]
                    self.assertEqual(symbols, molecule["atoms"])
                    np.testing.assert_array_equal(frame["coord"], coord)
                    self.assertNotIn("box", frame)
                    index += 1

    def test_the_objective_supplies_its_own_transform(self) -> None:
        """The mask, padding and target tokens follow the model vocabulary."""
        type_map = [*UNIMOL_ELEMENTS, "[MASK]"]
        tokens = unimol_vocabulary()
        carbon = tokens.index("C")
        tokens[0], tokens[carbon] = tokens[carbon], tokens[0]
        model = build(
            {
                "type_map": type_map,
                "descriptor": {
                    "type": "unimol",
                    "encoder_layers": 1,
                    "encoder_embed_dim": 16,
                    "encoder_attention_heads": 2,
                    "encoder_ffn_embed_dim": 32,
                    "max_atoms": 20,
                    "virtual_token_position": "origin",
                    "type_map_tokens": tokens,
                },
                "fitting_net": {
                    "type": "unimol_pretrain",
                    "attention_heads": 2,
                    "n_token": len(tokens),
                    "max_atoms": 20,
                },
            }
        )
        loss = build_loss({"type": "unimol", "mask_prob": 0.2}, model, 1.0)
        self.assertEqual(loss.pad_idx, tokens.index("[PAD]"))
        self.assertEqual(
            [r.key for r in loss.label_requirement],
            ["unimol_token_target", "unimol_coord_target"],
        )
        dst = os.path.join(self.tmp, "for_training")
        self._convert(dst, type_map=type_map)
        with closing(LmdbDataReader(dst, type_map)) as reader:
            plain = reader[0]
            reader.set_frame_transform(loss.frame_transform(type_map))
            corrupted = reader[0]
            repeated = reader[0]
        self.assertEqual(
            sorted(set(corrupted) - set(plain)),
            [
                "find_unimol_coord_target",
                "find_unimol_token_target",
                "unimol_coord_target",
                "unimol_token_target",
            ],
        )
        target = np.asarray(corrupted["unimol_token_target"])
        clean = np.asarray(corrupted["unimol_coord_target"]).reshape(-1, 3)
        noisy = np.asarray(corrupted["coord"]).reshape(-1, 3)
        np.testing.assert_allclose(clean.mean(axis=0), 0.0, atol=1e-6)
        moved = np.any(noisy != clean, axis=1)
        masked = np.asarray(corrupted["atype"]) == type_map.index("[MASK]")
        self.assertTrue(moved.any())
        self.assertTrue(moved[masked].all())
        self.assertTrue(np.all(target[moved] != tokens.index("[PAD]")))
        atoms = self.molecules[0]["atoms"]
        expected = np.array([tokens.index(symbol) for symbol in atoms])
        selected = target != tokens.index("[PAD]")
        np.testing.assert_array_equal(target[selected], expected[selected])
        self.assertFalse(np.array_equal(target, repeated["unimol_token_target"]))

    def test_sampled_draw_replays_after_transform_serialization(self) -> None:
        """Restore a transform and replay each row of a repeated draw."""
        type_map = [*UNIMOL_ELEMENTS, "[MASK]"]
        dst = os.path.join(self.tmp, "workers")
        self._convert(dst, type_map=type_map)
        with closing(LmdbDataReader(dst, type_map)) as reader:
            transform = UniMolFrameTransform(type_map, seed=1)
            reader.set_frame_transform(transform)
            first = reader.decode_batch([0, 0], draw=(17, 0, 1, 0))
            self.assertFalse(np.array_equal(first["coord"][0], first["coord"][1]))
            reader.set_frame_transform(pickle.loads(pickle.dumps(transform)))
            second = reader.decode_batch([0, 0], draw=(17, 0, 2, 0))
            self.assertFalse(np.array_equal(first["coord"], second["coord"]))
            replay = reader.decode_batch([0, 0], draw=(17, 0, 1, 0))
            for key in ("coord", "atype", "unimol_token_target"):
                np.testing.assert_array_equal(first[key], replay[key])

    def _convert(self, dst: str, **kwargs: object) -> dict:
        return convert_unimol_lmdb(self.src, dst, map_size=1 << 24, **kwargs)

    @staticmethod
    def _records(path: str) -> dict[bytes, bytes]:
        with lmdb.open(path, readonly=True) as env, env.begin() as txn:
            return dict(txn.cursor())

    def test_replacing_a_dataset(self) -> None:
        dst = os.path.join(self.tmp, "converted")
        self._convert(dst)
        with closing(LmdbDataReader(dst, list(UNIMOL_ELEMENTS))) as reader:
            self.assertEqual(len(reader), 5)
        before = set(os.listdir(self.tmp))
        self._convert(dst, max_conformers=1)
        with closing(LmdbDataReader(dst, list(UNIMOL_ELEMENTS))) as reader:
            self.assertEqual(len(reader), 2)
        self.assertEqual(set(os.listdir(self.tmp)), before)

    def test_conversion_preserves_unrelated_directories(self) -> None:
        dst = os.path.join(self.tmp, "output")
        for name in (dst, dst + ".partial", dst + ".replaced"):
            Path(name).mkdir()
            (Path(name) / "notes").write_text("keep")
        with self.assertRaisesRegex(ValueError, "non-LMDB"):
            self._convert(dst)
        self.assertEqual((Path(dst) / "notes").read_text(), "keep")
        os.rename(dst, dst + ".notes")
        self._convert(dst)
        for name in (dst + ".partial", dst + ".replaced"):
            self.assertEqual((Path(name) / "notes").read_text(), "keep")

    def test_failed_conversions_leave_original_records_in_place(self) -> None:
        dst = os.path.join(self.tmp, "preserved")
        self._convert(dst)
        original = self._records(dst)
        with self.assertRaises(FileNotFoundError):
            convert_unimol_lmdb(
                os.path.join(self.tmp, "missing.lmdb"), dst, map_size=1 << 24
            )
        self.assertEqual(self._records(dst), original)
        with self.assertRaisesRegex(ValueError, "no usable frame"):
            self._convert(dst, max_molecules=0)
        self.assertEqual(self._records(dst), original)

        with self.assertRaisesRegex(ValueError, "Invalid LMDB type_map"):
            self._convert(dst, type_map=[*UNIMOL_ELEMENTS, ""])
        self.molecules[1]["coordinates"][1][0, 0] = np.nan
        _write_unimol_lmdb(self.src, self.molecules)
        with self.assertRaisesRegex(ValueError, "Non-finite conformer"):
            self._convert(dst)
        self.assertEqual(self._records(dst), original)

    def test_limits_are_respected(self) -> None:
        dst = os.path.join(self.tmp, "limited")
        counts = self._convert(dst, max_molecules=1, max_conformers=2)
        self.assertEqual(counts["molecules"], 1)
        self.assertEqual(counts["frames"], 2)

        # A truncated conformer can have exactly the requested crop size.
        source = os.path.join(self.tmp, "truncated.lmdb")
        atoms = ["C", "O", "H", "H"]
        coords = np.arange(12).reshape(4, 3)
        _write_unimol_lmdb(
            source,
            [
                {"atoms": atoms, "coordinates": [coords[:2]]},
                {
                    "atoms": atoms,
                    "coordinates": [coords[:2], coords, coords + 100, ["invalid"]],
                },
                {"atoms": atoms[:2], "coordinates": [coords[:2]]},
            ],
        )
        with lmdb.open(source, subdir=False) as env, env.begin(write=True) as txn:
            txn.put(b"3", b"")
        counts = convert_unimol_lmdb(
            source,
            dst,
            max_molecules=2,
            max_conformers=3,
            max_atoms=2,
            map_size=1 << 24,
        )
        self.assertEqual(
            counts, {"molecules": 2, "frames": 3, "cropped": 1, "skipped": 2}
        )
        with closing(LmdbDataReader(dst, list(UNIMOL_ELEMENTS))) as reader:
            frame = reader[0]
            self.assertNotIn("__metadata__", frame)
            np.testing.assert_array_equal(reader.frame_system_ids, [0, 0, 1])
            rows = (frame["coord"][:, 0] / 3).astype(int).tolist()
            self.assertEqual(len(rows), 2)
            self.assertLess(rows[0], rows[1])
            self.assertEqual(
                [UNIMOL_ELEMENTS[i] for i in frame["atype"]], [atoms[i] for i in rows]
            )
            np.testing.assert_array_equal(frame["coord"], coords[rows])
            second = reader[1]
            np.testing.assert_array_equal(second["atype"], frame["atype"])
            np.testing.assert_array_equal(second["coord"], coords[rows] + 100)
            np.testing.assert_array_equal(reader[2]["coord"], coords[:2])
        # The two-atom subset and the complete two-atom molecule have the
        # same output width. Only the original record and row IDs distinguish them.
        records = self._records(dst)
        sources = [
            msgpack.unpackb(records[f"{i:012d}".encode()])["__metadata__"][
                "unimol_source"
            ]
            for i in range(3)
        ]
        self.assertEqual([s["key"] for s in sources], [b"1", b"1", b"2"])
        self.assertEqual([s["conformer_index"] for s in sources], [1, 2, 0])
        self.assertEqual([s["atom_count"] for s in sources], [4, 4, 2])
        self.assertEqual([s["atom_indices"] for s in sources], [rows, rows, None])

    def test_2d_conformer_preserves_hydrogen_order(self) -> None:
        pytest.importorskip("rdkit")
        source = os.path.join(self.tmp, "hydrogens.lmdb")
        dst = os.path.join(self.tmp, "planar")
        _write_unimol_lmdb(
            source,
            [
                {"atoms": list("HOH"), "smi": "[H]O[H]", "coordinates": []},
                {"atoms": list("COHHHH"), "smi": "CO[H]", "coordinates": []},
            ],
        )
        counts = convert_unimol_lmdb(
            source, dst, add_2d_conformer=True, map_size=1 << 24
        )
        self.assertEqual(counts["frames"], 2)
        with closing(LmdbDataReader(dst, ["O", "H", "C"])) as reader:
            np.testing.assert_array_equal(reader[0]["atype"], [1, 0, 1])
            methanol = reader[1]
            np.testing.assert_array_equal(methanol["atype"], [2, 0, 1, 1, 1, 1])
            # RDKit appends all C-H sites before O-H when it expands CO.
            coord = methanol["coord"]
            distances = np.linalg.norm(coord[2:, None] - coord[None, :2], axis=2)
            np.testing.assert_array_equal(distances.argmin(axis=1), [0, 0, 0, 1])
        frame = msgpack.unpackb(self._records(dst)[b"000000000000"])
        self.assertIsNone(frame["__metadata__"]["unimol_source"]["conformer_index"])


if __name__ == "__main__":
    unittest.main()
