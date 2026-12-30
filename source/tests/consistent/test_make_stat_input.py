# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check statistical samples against stored labels and per-frame type counts."""

from pathlib import (
    Path,
)

import numpy as np

from deepmd.data.fields import (
    DataRequirementItem,
)
from deepmd.data.system import (
    DeepmdDataSystem,
)
from deepmd.dpmodel.stats.samples import (
    make_stat_input,
)

DATA = Path(__file__).parents[1] / "data"


def _samples(
    paths: list[Path],
    type_map: list[str],
    *extra: DataRequirementItem,
    one_pass: bool = False,
) -> list[dict]:
    systems = [str(path) for path in paths]
    requirements = [
        DataRequirementItem("energy", 1, high_prec=True),
        DataRequirementItem("force", 3, atomic=True),
        *extra,
    ]
    data = DeepmdDataSystem(systems, batch_size=1, test_size=1, type_map=type_map)
    data.add_data_requirements(requirements)
    samples = make_stat_input(data, 2, one_pass=one_pass)
    assert len(samples) == len(systems)
    for row in samples:
        nf, nloc = row["atype"].shape
        assert row["box"].shape == (nf, 9)
        assert row["natoms"].shape == (nf, 2 + len(type_map))
        assert row["coord"].shape == (nf, nloc * 3)
        for field in requirements:
            width = field.ndof * nloc if field.atomic else field.ndof
            assert row[field.key].shape == (nf, width)
    return samples


def test_water_parameters() -> None:
    """Only the first ordinary water system supplies frame and atom parameters."""
    water = DATA / "water"
    samples = _samples(
        [water / "data_0", water / "data_1"],
        ["O", "H"],
        DataRequirementItem("fparam", 2),
        DataRequirementItem("aparam", 1, atomic=True),
    )
    for index, row in enumerate(samples):
        assert row["atype"].shape == (2, 192)
        assert row["find_fparam"] == row["find_aparam"] == (index == 0)
    np.testing.assert_array_equal(samples[1]["fparam"], np.zeros((2, 2)))


def test_mixed_type_counts() -> None:
    (sample,) = _samples([DATA / "data_mixed_type"], ["O", "H"])
    counts = sample["real_natoms_vec"]
    assert counts.shape == (2, 4)
    np.testing.assert_array_equal(
        counts[:, 2:], (sample["atype"][..., None] == [0, 1]).sum(axis=1)
    )


def test_spin() -> None:
    """One pass limits the sampler to the available frames in a short system."""
    nio = DATA / "NiO"
    samples = _samples(
        [nio / "data_0", nio / "single"],
        ["Ni", "O"],
        DataRequirementItem("spin", 3, atomic=True, must=True),
        one_pass=True,
    )
    assert [row["spin"].shape[0] for row in samples] == [2, 1]
    single = nio / "single"
    types = np.loadtxt(single / "type.raw", dtype=int).reshape(1, -1)
    np.testing.assert_array_equal(samples[1]["atype"], types)
    for key in ("box", "coord", "energy", "force", "spin"):
        expected = np.load(single / "set.000" / f"{key}.npy").reshape(1, -1)
        np.testing.assert_array_equal(samples[1][key], expected)
