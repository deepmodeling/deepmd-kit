# SPDX-License-Identifier: LGPL-3.0-or-later
import numpy as np
import pytest

from deepmd.dpmodel.descriptor import (
    DescrptSeA,
)
from deepmd.dpmodel.fitting import (
    InvarFitting,
)
from deepmd.dpmodel.model.ener_model import (
    EnergyModel,
)

from ...seed import (
    GLOBAL_SEED,
)
from .case_single_frame_with_nlist import (
    TestCaseSingleFrameWithNlist,
    TestCaseSingleFrameWithoutNlist,
)


@pytest.mark.parametrize("lower", [False, True])
def test_model_precision_and_roundtrip(lower: bool) -> None:
    """Reduced energies retain double precision on either input interface."""
    case = (
        TestCaseSingleFrameWithNlist() if lower else TestCaseSingleFrameWithoutNlist()
    )
    case.setUp()
    ds = DescrptSeA(case.rcut, case.rcut_smth, case.sel, seed=GLOBAL_SEED)
    ft = InvarFitting(
        "energy",
        case.nt,
        ds.get_dim_out(),
        1,
        mixed_types=ds.mixed_types(),
        numb_fparam=2,
        numb_aparam=3,
        seed=GLOBAL_SEED,
    )
    model = EnergyModel(ds, ft, type_map=["foo", "bar"])
    rng = np.random.default_rng(GLOBAL_SEED)
    fparam = rng.normal(size=(case.nf, 2))
    aparam = rng.normal(size=(case.nf, case.nloc, 3))

    def evaluate(model: EnergyModel, dtype: type) -> dict:
        if lower:
            return model.call_lower(
                case.coord_ext.astype(dtype),
                case.atype_ext,
                case.nlist,
                fparam=fparam,
                aparam=aparam,
            )
        return model.call(
            case.coord.astype(dtype),
            case.atype,
            case.cell.astype(dtype),
            fparam=fparam,
            aparam=aparam,
        )

    double = evaluate(model, np.float64)
    single = evaluate(model, np.float32)
    restored = evaluate(EnergyModel.deserialize(model.serialize()), np.float64)
    assert {"atom_energy", "energy"} <= double.keys()
    assert double.keys() == single.keys() == restored.keys()
    for key, value in double.items():
        if value is None:
            assert single[key] is None and restored[key] is None
            continue
        assert value.dtype == (np.int32 if key == "mask" else np.float64)
        expected_dtype = np.float64 if key in {"energy", "virial"} else np.float32
        assert single[key].dtype == expected_dtype
        np.testing.assert_allclose(single[key], value)
        np.testing.assert_allclose(restored[key], value)
