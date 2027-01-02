# SPDX-License-Identifier: LGPL-3.0-or-later
import shutil
from contextlib import (
    closing,
)
from typing import (
    Any,
)
from unittest.mock import (
    patch,
)

import lmdb
import msgpack
import numpy as np
import pytest

from deepmd.data.reading.fields import (
    DataRequirementItem,
)
from deepmd.train.loss.potential.energy import (
    EnergyLoss,
)
from deepmd.train.sampling.lmdb import (
    prefetch,
)
from deepmd.train.sampling.lmdb.stream import (
    LmdbDataSystem,
)
from deepmd.train.sampling.plan.group import (
    GroupedDataSystem,
)
from deepmd.train.sampling.plan.sources import (
    DataSelection,
    bind_batches,
)
from tests.cases.sources.lmdb import (
    phantom_hessians,
)


def _system(path: str, **kwargs: Any) -> LmdbDataSystem:
    options = {"batch_size": 2, "seed": 7, "num_workers": 0, **kwargs}
    return LmdbDataSystem(path, ["O", "H"], **options)


def _bind_projections(
    dataset: LmdbDataSystem | GroupedDataSystem, *, validation: bool = False
) -> None:
    loss = EnergyLoss(
        starter_learning_rate=1.0,
        start_pref_h=1.0,
        limit_pref_h=1.0,
        start_pref_pf=1.0,
        limit_pref_pf=1.0,
        hvp={"num_probes": 2},
    )

    split = "validation" if validation else "training"
    bind_batches(
        dataset,
        [*loss.label_requirement, DataRequirementItem("atom_energy", 1, atomic=True)],
        ragged=not validation,
        transform=loss.frame_transform(
            dataset.type_map, f"task/{split}", validation=validation
        ),
    )


@pytest.fixture(scope="module")
def projection_sources(tmp_path_factory: pytest.TempPathFactory) -> tuple[str, str]:
    root = tmp_path_factory.mktemp("projection_sources")
    path = phantom_hessians(root)
    # A projected task needs the stored Hessian but never consumes auxiliary data.
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        key = b"000000000000"
        frame = msgpack.unpackb(txn.get(key))
        frame["auxiliary"]["data"] = b"x"
        txn.put(key, msgpack.packb(frame))
    replica = str(shutil.copytree(path, root / "other" / "renamed.lmdb"))
    return path, replica


@pytest.mark.cpu_ci
def test_projected_labels_follow_the_consumed_draw(
    projection_sources: tuple[str, str],
) -> None:
    """A peek and restart reproduce the probes and hand-computed projection."""
    path, _ = projection_sources
    with closing(_system(path, batch_size="mix:120", num_workers=2)) as data:
        _bind_projections(data)
        with patch.object(
            prefetch, "_merge_worker_chunks", wraps=prefetch._merge_worker_chunks
        ) as merge:
            first = data.get_batch()
            assert len(merge.call_args.args[0]) == 2
        assert "hessian" not in first and "auxiliary" not in first
        assert (first["atype"] >= 0).all()
        for counts in ("natoms", "real_natoms_vec"):
            np.testing.assert_array_equal(first[counts][:, 0], first["n_node"])
            np.testing.assert_array_equal(first[counts][:, 2:].sum(1), first["n_node"])
        offset = 0
        for n in first["n_node"]:
            nodes = slice(offset, offset + n)
            d = 3 * n
            z = first["hvp_probe"][nodes].reshape(d, 2)
            np.testing.assert_array_equal(np.abs(z), 1)
            expected = np.arange(d * d).reshape(d, d) @ z
            np.testing.assert_array_equal(first["hvp"][nodes].reshape(d, 2), expected)
            rows = np.delete(np.arange(n + 1), 1)
            np.testing.assert_array_equal(first["atom_energy"][nodes, 0], rows)
            np.testing.assert_array_equal(
                first["atom_pref"].reshape(-1, 3)[nodes, 0], rows
            )
            offset += n
        saved = data.state_dict()
        pending = data.peek_batch()
        assert data.state_dict() == saved
        np.testing.assert_array_equal(data.get_batch()["hvp"], pending["hvp"])
        # The same frame appears once per pass, in a different shuffled row.
        row = pending["fid"].index(first["fid"][0])
        start = pending["n_node"][:row].sum()
        n = first["n_node"][0]
        assert not np.array_equal(
            first["hvp_probe"][:n], pending["hvp_probe"][start : start + n]
        )

    with closing(_system(path, batch_size="mix:120")) as resumed:
        resumed.load_state_dict(saved)
        _bind_projections(resumed)
        stats = next(resumed.iter_stat_batches(0))
        assert stats["find_atom_energy"] and "atom_energy" in stats
        restored = resumed.get_batch()
        for name in ("hvp_probe", "hvp"):
            np.testing.assert_array_equal(restored[name], pending[name])


@pytest.mark.cpu_ci
def test_source_identity_controls_projection_stream(
    projection_sources: tuple[str, str],
) -> None:
    """Copies retain the same projections. Logical sources draw independently."""
    path, replica = projection_sources
    with closing(_system(path, batch_size="mix:120")) as original:
        _bind_projections(original)
        first = original.get_batch()
    selection = DataSelection({"systems": [replica, replica], "batch_size": "mix:120"})
    with closing(selection.open(["O", "H"], seed=7)) as group:
        _bind_projections(group)
        copied, independent = (reader.get_batch() for reader in group.children)
        assert (copied["sid"], independent["sid"]) == (0, 1)
        for name in ("fid", "hvp_probe", "hvp"):
            np.testing.assert_array_equal(first[name], copied[name])
        np.testing.assert_array_equal(copied["fid"], independent["fid"])
        assert not np.array_equal(copied["hvp_probe"], independent["hvp_probe"])


@pytest.mark.cpu_ci
def test_validation_probes_follow_frame_ids(
    projection_sources: tuple[str, str],
) -> None:
    """Validation probes ignore the batch, worker count and physical path."""
    path, replica = projection_sources
    with closing(_system(path, batch_size="mix:120")) as validation:
        _bind_projections(validation, validation=True)
        fixed = validation.get_batch()
        padding = fixed["atype"] < 0
        assert padding.any()
        for name in ("hvp_probe", "hvp"):
            np.testing.assert_array_equal(fixed[name][padding], 0)
        repeated = validation.get_batch()
        np.testing.assert_array_equal(
            fixed["hvp"][np.argsort(fixed["fid"])],
            repeated["hvp"][np.argsort(repeated["fid"])],
        )

    with closing(_system(replica, batch_size=2, num_workers=2, seed=19)) as other:
        _bind_projections(other, validation=True)
        by_id = {fid: row for row, fid in enumerate(fixed["fid"])}
        for _ in range(other.get_batch_pass_length()):
            batch = other.get_batch()
            rows = [by_id[fid] for fid in batch["fid"]]
            for name in ("hvp_probe", "hvp"):
                np.testing.assert_array_equal(
                    batch[name], fixed[name][rows, : batch[name].shape[1]]
                )
