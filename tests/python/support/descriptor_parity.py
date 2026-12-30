# SPDX-License-Identifier: LGPL-3.0-or-later
from collections.abc import (
    Callable,
)
from typing import (
    Any,
)

import array_api_compat
import numpy as np

from deepmd.dpmodel.array_api import (
    to_numpy_array,
)
from deepmd.dpmodel.neighbor.graph import (
    build_bounded_graph,
    build_neighbor_graph,
)
from deepmd.dpmodel.neighbor.nlist import (
    build_neighbor_list,
    extend_coord_with_ghosts,
)

from .model_parity import (
    _water_inputs,
)
from .serialization import (
    PortableRecordTest,
)


class DescriptorTest(PortableRecordTest):
    """Compare descriptors on the same water geometry and neighbor layout."""

    mixed_types = False
    charge_spin: np.ndarray | None = None

    def setUp(self) -> None:
        self.ntypes = 2
        self.coords, self.atype, self.box = _water_inputs()
        self.nloc = self.atype.shape[1]
        precision = self.data.get("precision", "float64")
        if precision == "float32":
            self.rtol = self.atol = 1e-4
        elif precision != "float64":
            raise ValueError(f"Unknown precision: {precision}")

    def extract_ret(self, ret: Any) -> tuple[np.ndarray, ...]:
        # The descriptor and rotation basis are atom outputs. Edge features
        # have distinct padded and compact layouts in the two readers.
        return ret[:2]

    def evaluate(self, model: Any, asarray: Callable) -> tuple:
        self.assertEqual(model.get_ntypes(), self.ntypes)
        self.assertEqual(model.mixed_types(), self.mixed_types)
        coord = asarray(self.coords)
        atype = asarray(self.atype)
        box = asarray(self.box.reshape(1, 3, 3))
        if array_api_compat.is_torch_array(coord):
            from deepmd.execution.runtime.env import (
                PRECISION_DICT,
            )

            if model.requires_full_neighbor_list():
                graph = build_neighbor_graph(coord, atype, box, model.get_rcut())
            else:
                graph = build_bounded_graph(
                    coord,
                    atype,
                    box,
                    model.get_rcut(),
                    model.get_nsel(),
                    edge_dtype=PRECISION_DICT.get(model.ranked_edge_precision()),
                )
            conditions = {}
            if self.charge_spin is not None:
                conditions["charge_spin"] = asarray(self.charge_spin)
            features = model(graph, atype.flatten(), **conditions)
            return tuple(
                None if value is None else to_numpy_array(value)[None]
                for value in features
            )

        ext_coords, ext_atype, mapping = extend_coord_with_ghosts(
            coord, atype, box, model.get_rcut()
        )
        nlist = build_neighbor_list(
            ext_coords,
            ext_atype,
            self.nloc,
            model.get_rcut(),
            model.get_sel(),
            distinguish_types=not self.mixed_types,
        )
        kwargs = {"nlist": nlist, "mapping": mapping, "fparam": None}
        if hasattr(model, "get_dim_chg_spin") and model.get_dim_chg_spin() > 0:
            kwargs["charge_spin"] = (
                asarray(self.charge_spin) if self.charge_spin is not None else None
            )
        return tuple(
            to_numpy_array(value) for value in model(ext_coords, ext_atype, **kwargs)
        )
