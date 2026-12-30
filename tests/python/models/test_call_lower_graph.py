# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare graph reductions with independently evaluated NumPy atomic energies."""

import unittest

import numpy as np

from deepmd.dpmodel.descriptor.dpa1 import (
    DescrptDPA1,
)
from deepmd.dpmodel.fitting import (
    InvarFitting,
)
from deepmd.dpmodel.model.ener_model import (
    EnergyModel,
)
from deepmd.dpmodel.neighbor.graph import (
    from_dense_quartet,
)
from deepmd.dpmodel.neighbor.nlist import (
    extend_input_and_build_neighbor_list,
)


class TestCallLowerGraph(unittest.TestCase):
    def _make_model(self):
        ds = DescrptDPA1(
            rcut=4.0,
            rcut_smth=0.5,
            sel=[30],
            ntypes=2,
            attn_layer=0,
            axis_neuron=2,
            neuron=[6, 12],
        )
        ft = InvarFitting(
            "energy",
            2,
            ds.get_dim_out(),
            1,
            mixed_types=ds.mixed_types(),
        )
        return EnergyModel(ds, ft, type_map=["foo", "bar"])

    def setUp(self) -> None:
        rng = np.random.default_rng(2)
        self.nloc = 4
        self.coord = rng.normal(size=(1, self.nloc, 3)) * 1.5
        self.atype = np.array([[0, 1, 0, 1]], dtype=np.int64)

    def test_graph_lower_matches_atomic_energies(self) -> None:
        """The atomic and reduced energies use the same set of neighbors."""
        model = self._make_model()
        (
            ext_coord,
            ext_atype,
            mapping,
            nlist,
        ) = extend_input_and_build_neighbor_list(
            self.coord,
            self.atype,
            model.get_rcut(),
            model.get_sel(),
            mixed_types=model.mixed_types(),
            box=None,
        )

        atomic = model.atomic_model.forward_common_atomic(
            ext_coord, ext_atype, nlist, mapping=mapping
        )["energy"]

        ng = from_dense_quartet(ext_coord, nlist, mapping)
        nloc = nlist.shape[1]
        out = model.call_lower_graph(
            atype=ext_atype.reshape(-1)[:nloc],
            n_node=ng.n_node,
            edge_index=ng.edge_index,
            edge_vec=ng.edge_vec,
            edge_mask=ng.edge_mask,
        )

        # reduced per-frame energy
        np.testing.assert_allclose(
            out["energy_redu"], atomic.sum(axis=1), rtol=1e-12, atol=1e-12
        )
        # per-atom energy
        np.testing.assert_allclose(
            out["energy"].reshape(atomic.shape),
            atomic,
            rtol=1e-12,
            atol=1e-12,
        )


if __name__ == "__main__":
    unittest.main()
