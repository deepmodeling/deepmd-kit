# SPDX-License-Identifier: LGPL-3.0-or-later
import numpy as np
import pytest

from deepmd.dpmodel.atomic_model.geometry import (
    build_batch_graph,
)
from deepmd.dpmodel.descriptor import (
    DescrptSeA,
)
from deepmd.dpmodel.fitting import (
    InvarFitting,
)
from deepmd.dpmodel.model.ener_model import (
    EnergyModel,
)

from ...cases.data.graphs import (
    FixedNeighbors,
)
from ...cases.data.neighbor_lists import (
    TestCaseSingleFrameWithNlist,
    TestCaseSingleFrameWithoutNlist,
)
from ...cases.seed import (
    GLOBAL_SEED,
)


@pytest.mark.parametrize(
    ("external", "precision"),
    [(False, "float64"), (True, "float64"), (False, "float32")],
)
def test_model_precision_and_roundtrip(external: bool, precision: str) -> None:
    """Reduced energies retain double precision on either input interface."""
    case = (
        TestCaseSingleFrameWithNlist()
        if external
        else TestCaseSingleFrameWithoutNlist()
    )
    case.setUp()
    ds = DescrptSeA(
        case.rcut, case.rcut_smth, case.sel, precision=precision, seed=GLOBAL_SEED
    )
    ft = InvarFitting(
        "energy",
        case.nt,
        ds.get_dim_out(),
        1,
        mixed_types=ds.mixed_types(),
        numb_fparam=2,
        numb_aparam=3,
        precision="float64",
        seed=GLOBAL_SEED,
    )
    model = EnergyModel(ds, ft, type_map=["foo", "bar"])
    rng = np.random.default_rng(GLOBAL_SEED)
    fparam = rng.normal(size=(case.nf, 2))
    aparam = rng.normal(size=(case.nf, case.nloc, 3))

    def evaluate(model: EnergyModel, dtype: type) -> dict:
        if external:
            positions = case.coord_ext.reshape(case.nf, case.nall, 3).astype(dtype)
            provider = FixedNeighbors(
                positions, case.atype_ext, case.nlist, case.mapping
            )
            return model(
                positions[:, : case.nloc],
                case.atype_ext[:, : case.nloc],
                neighbor_list=provider,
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
        if key == "mask":
            assert single[key].dtype == np.int32
        else:
            expected_dtype = np.float64 if key in {"energy", "virial"} else np.float32
            assert single[key].dtype == expected_dtype
        np.testing.assert_allclose(single[key], value)
        np.testing.assert_allclose(restored[key], value)

    if not external:
        # Gathering frame zero alone would silently drop the second row.
        with pytest.raises(ValueError, match="fparam"):
            model(
                case.coord,
                case.atype,
                case.cell,
                fparam=np.vstack((fparam, -fparam)),
                aparam=aparam,
            )
        # Geometry and output precision follow the positions even when the
        # descriptor computes each displacement in lower precision.
        graph, types, _ = build_batch_graph(
            model.atomic_model, case.coord, case.atype, case.cell
        )
        assert graph.edge_vec.dtype == np.dtype(precision)
        prepared = model.call_lower_graph(
            types,
            graph.n_node,
            graph.edge_index,
            graph.edge_vec,
            graph.edge_mask,
            selection=graph.selection,
            fparam=fparam,
            aparam=aparam.reshape(-1, 3),
        )
        flat = model.call_common(
            case.coord,
            case.atype,
            case.cell,
            fparam=fparam,
            aparam=aparam.reshape(case.nf, -1),
        )
        for key, name in (("energy", "atom_energy"), ("energy_redu", "energy")):
            expected = double[name]
            assert prepared[key].dtype == flat[key].dtype == expected.dtype
            np.testing.assert_array_equal(
                prepared[key].reshape(expected.shape), expected
            )
            np.testing.assert_array_equal(flat[key], expected)
