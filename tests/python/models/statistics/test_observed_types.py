# SPDX-License-Identifier: LGPL-3.0-or-later
"""Element coverage for descriptor statistics and composite models."""

from pathlib import (
    Path,
)

import numpy as np
import pytest

from deepmd.dpmodel.composition.terms.learned import (
    DPAtomicModel,
)
from deepmd.dpmodel.composition.terms.pairtab import (
    PairTabAtomicModel,
)
from deepmd.dpmodel.composition.terms.switch import (
    DPZBLLinearEnergyAtomicModel,
)
from deepmd.dpmodel.descriptor.dpa1.descriptor import (
    DescrptDPA1,
)
from deepmd.dpmodel.elements.output_bias import (
    preset_type_check,
)
from deepmd.dpmodel.fitting.projection.invariant import (
    InvarFitting,
)
from deepmd.dpmodel.stats.bias import (
    collect_observed_types,
)
from deepmd.train.prepare.stat_cache import (
    DirectoryCache,
)


def test_only_physical_sources_contribute_to_coverage() -> None:
    samples = [
        {"atype": np.array([[0, -1, 2], [0, 5, 2]]), "n_sources": 2},
        {"atype": np.array([[1, -2]])},
    ]
    types = ["O", "H", "Au"]
    check = preset_type_check({"energy": [2]}, types)
    assert collect_observed_types(samples, types, check_preset=check) == ["H", "O"]


def test_linear_model_propagates_observed_elements(tmp_path: Path) -> None:
    """Real atoms set the parent and child metadata even without a bias fit."""
    types = ["H", "O", "Au"]
    table = tmp_path / "pairs.txt"
    # Three types give six independent pair columns at each tabulated radius.
    radii = np.arange(1, 5) * 0.005
    np.savetxt(
        table, np.column_stack((radii, (0.02 - radii[:, None]) * np.arange(1, 7)))
    )
    pair = PairTabAtomicModel(tab_file=str(table), rcut=0.02, sel=2, type_map=types)
    sample = [
        {
            "atype": np.array([[0, 1]]),
            "coord": np.array([[0.0, 0.0, 0.0, 0.35, 0.0, 0.0]]),
            "box": None,
        }
    ]
    cache = tmp_path / "pair"
    (cache / "H O Au").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="observed_type"):
        DirectoryCache(cache / "H O Au").load_observed_types()
    pair.compute_or_load_stat(
        lambda: sample,
        stat_file_path=DirectoryCache(str(cache), mode="a"),
        compute_or_load_out_stat=False,
    )
    assert DirectoryCache(cache / "H O Au").load_observed_types() == ["H", "O"]
    pair.compute_or_load_stat(
        lambda: sample,
        preset_observed_type=types,
        compute_or_load_out_stat=False,
    )
    assert pair.observed_type == types

    descriptor = DescrptDPA1(rcut_smth=0.3, rcut=0.4, sel=[3], ntypes=len(types))
    fitting = InvarFitting(
        "energy",
        len(types),
        descriptor.get_dim_out(),
        1,
        mixed_types=descriptor.mixed_types(),
    )
    learned = DPAtomicModel(descriptor, fitting, type_map=types)
    model = DPZBLLinearEnergyAtomicModel(
        learned, pair, sw_rmin=0.1, sw_rmax=0.25, type_map=types
    )
    model.compute_or_load_stat(lambda: sample, compute_or_load_out_stat=False)
    assert (
        model.observed_type == learned.observed_type == pair.observed_type == ["H", "O"]
    )
