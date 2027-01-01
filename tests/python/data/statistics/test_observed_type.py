# SPDX-License-Identifier: LGPL-3.0-or-later
"""Element coverage for descriptor statistics and composite models."""

from pathlib import (
    Path,
)

import numpy as np
import pytest

from deepmd.dpmodel.atomic_model import (
    DPAtomicModel,
)
from deepmd.dpmodel.atomic_model.linear_atomic_model import (
    DPZBLLinearEnergyAtomicModel,
)
from deepmd.dpmodel.atomic_model.pairtab_atomic_model import (
    PairTabAtomicModel,
)
from deepmd.dpmodel.elements.output_bias import (
    preset_type_check,
)
from deepmd.dpmodel.stats.bias import (
    collect_observed_types,
)
from deepmd.dpmodel.stats.cache import (
    load_observed_types,
)
from deepmd.execution.descriptors import (
    DescrptDPA1,
)
from deepmd.execution.heads import (
    InvarFitting,
)
from deepmd.files.paths import (
    DPPath,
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
        load_observed_types(DPPath(str(cache / "H O Au"), mode="r"))
    pair.compute_or_load_stat(
        lambda: sample,
        stat_file_path=DPPath(str(cache), mode="a"),
        compute_or_load_out_stat=False,
    )
    assert load_observed_types(DPPath(str(cache / "H O Au"), mode="r")) == ["H", "O"]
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
