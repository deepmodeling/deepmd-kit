# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare the statistical samples produced by the NumPy and PyTorch readers."""

from pathlib import (
    Path,
)

import numpy as np
import pytest

from deepmd.data.fields import (
    DataRequirementItem,
)
from deepmd.data.system import (
    DeepmdDataSystem,
)
from deepmd.dpmodel.stats.samples import (
    collect_batches,
    make_stat_input,
)

from .common import (
    INSTALLED_PT,
)

if INSTALLED_PT:
    from deepmd.pt.utils.dataloader import (
        DpLoaderSet,
    )
    from deepmd.pt.utils.stat import make_stat_input as make_pt_stat_input
    from deepmd.pt.utils.utils import (
        to_numpy_array,
    )

pytestmark = pytest.mark.skipif(not INSTALLED_PT, reason="PyTorch is not installed")
TESTS_DIR = Path(__file__).parents[1]


def _samples(
    paths: list[Path],
    type_map: list[str],
    *extra: DataRequirementItem,
    one_pass: bool = False,
) -> tuple[list[dict], list[dict]]:
    systems = [str(path) for path in paths]
    requirements = [
        DataRequirementItem("energy", 1, high_prec=True),
        DataRequirementItem("force", 3, atomic=True),
        *extra,
    ]
    data = DeepmdDataSystem(systems, batch_size=1, test_size=1, type_map=type_map)
    data.add_data_requirements(requirements)
    universal = make_stat_input(data, 2, one_pass=one_pass)

    loader = DpLoaderSet(systems, batch_size=1, type_map=type_map, seed=10)
    loader.add_data_requirement(requirements)
    pt = make_pt_stat_input(loader.systems, loader.dataloaders, 2)
    assert len(universal) == len(pt) == len(systems)

    # The readers shuffle independently. Atomic fields have a flattened atom
    # axis in NumPy and a separate component axis in PyTorch.
    for row, tensors in zip(universal, pt, strict=True):
        nf, nloc = row["atype"].shape
        assert tensors["atype"].shape == (nf, nloc)
        assert row["box"].shape == tensors["box"].shape == (nf, 9)
        assert row["natoms"].shape == tensors["natoms"].shape == (nf, 2 + len(type_map))
        assert row["coord"].shape == (nf, nloc * 3)
        assert tensors["coord"].shape == (nf, nloc, 3)
        for field in requirements:
            key = field.key
            flag = f"find_{key}"
            if key == "fparam" and not row[flag]:
                # The PT sampler omits missing frame parameters for default injection.
                assert key not in tensors and flag not in tensors
                continue
            assert tensors[flag].item() == row[flag]
            if field.atomic:
                assert row[key].shape == (nf, nloc * field.ndof)
                assert tensors[key].shape == (nf, nloc, field.ndof)
            else:
                assert row[key].shape == tensors[key].shape == (nf, field.ndof)
    return universal, pt


def test_water_parameters() -> None:
    """Only the first ordinary water system supplies frame and atom parameters."""
    water = TESTS_DIR / "pt" / "model" / "water" / "data"
    universal, _ = _samples(
        [water / "data_0", water / "data_1"],
        ["O", "H"],
        DataRequirementItem("fparam", 2),
        DataRequirementItem("aparam", 1, atomic=True),
    )
    for index, row in enumerate(universal):
        assert row["atype"].shape == (2, 192)
        assert row["find_fparam"] == row["find_aparam"] == (index == 0)
    np.testing.assert_array_equal(universal[1]["fparam"], np.zeros((2, 2)))


def test_mixed_type_counts() -> None:
    universal, pt = _samples(
        [TESTS_DIR / "tf" / "finetune" / "data_mixed_type"], ["O", "H"]
    )
    for row in (universal[0], pt[0]):
        atype = to_numpy_array(row["atype"])
        counts = to_numpy_array(row["real_natoms_vec"])
        assert counts.shape == (2, 4)
        np.testing.assert_array_equal(
            counts[:, 2:], (atype[..., None] == [0, 1]).sum(axis=1)
        )


@pytest.mark.parametrize("one_pass", [False, True])
def test_spin(one_pass: bool) -> None:
    """Both readers stop at the available frames in a short system."""
    nio = TESTS_DIR / "pt" / "NiO" / "data"
    universal, pt = _samples(
        [nio / "data_0", nio / "single"],
        ["Ni", "O"],
        DataRequirementItem("spin", 3, atomic=True, must=True),
        one_pass=one_pass,
    )
    assert [row["spin"].shape[0] for row in universal] == [2, 1]
    for key in ("atype", "box", "coord", "energy", "force", "spin"):
        expected = universal[1][key]
        np.testing.assert_array_equal(
            to_numpy_array(pt[1][key]).reshape(expected.shape), expected
        )


def test_collect_batches_short_system() -> None:
    """The TF sampling path does not resample a short system either."""
    nio = TESTS_DIR / "pt" / "NiO" / "data"
    data = DeepmdDataSystem(
        [str(nio / "data_0"), str(nio / "single")],
        batch_size=1,
        test_size=1,
        type_map=["Ni", "O"],
    )
    stat = collect_batches(data, 2, merge_sys=False)
    assert [len(batches) for batches in stat["box"]] == [2, 1]
