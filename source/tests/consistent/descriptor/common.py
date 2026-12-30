# SPDX-License-Identifier: LGPL-3.0-or-later
from collections.abc import (
    Callable,
)
from typing import (
    Any,
)

import array_api_compat
import numpy as np

from deepmd.dpmodel.common import (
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
from deepmd.env import (
    GLOBAL_NP_FLOAT_PRECISION,
)

from ..common import (
    INSTALLED_PT_EXPT,
    ArrayAPITest,
)


class DescriptorTest(ArrayAPITest):
    """Compare descriptors on the same water geometry and neighbor layout."""

    mixed_types = False
    charge_spin: np.ndarray | None = None

    def setUp(self) -> None:
        self.ntypes = 2
        self.coords = np.array(
            [
                12.83,
                2.56,
                2.18,
                12.09,
                2.87,
                2.74,
                00.25,
                3.32,
                1.68,
                3.36,
                3.00,
                1.81,
                3.51,
                2.51,
                2.60,
                4.27,
                3.22,
                1.56,
            ],
            dtype=GLOBAL_NP_FLOAT_PRECISION,
        )
        self.atype = np.array([0, 1, 1, 0, 1, 1], dtype=np.int32)
        self.box = np.array(
            [13.0, 0.0, 0.0, 0.0, 13.0, 0.0, 0.0, 0.0, 13.0],
            dtype=GLOBAL_NP_FLOAT_PRECISION,
        )
        self.natoms = np.array([6, 6, 2, 4], dtype=np.int32)

        precision = self.data.get("precision", "float64")
        if precision == "float32":
            self.rtol = self.atol = 1e-4
        elif precision != "float64":
            raise ValueError(f"Unknown precision: {precision}")

    def extract_ret(self, ret: Any) -> tuple[np.ndarray, ...]:
        return (ret[0],)

    def evaluate(self, model: Any, asarray: Callable) -> tuple:
        coord = asarray(self.coords.reshape(1, -1, 3))
        atype = asarray(self.atype.reshape(1, -1))
        box = asarray(self.box.reshape(1, 3, 3))
        if array_api_compat.is_torch_array(coord):
            from deepmd.pt_expt.runtime.env import (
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
            features = model.call_graph(graph, atype.flatten(), **conditions)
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
            self.natoms[0],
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


class DescriptorAPITest:
    """Compare the dpmodel and PyTorch descriptor interfaces."""

    def _assert_method_equal(
        self, ref_obj: Any, obj: Any, method_name: str, err_msg: str
    ) -> None:
        """Assert a method returns the same value on both objects.

        Handles the case where a method raises NotImplementedError or
        AttributeError: both objects must raise for the check to pass.
        """
        ref_raised = False
        obj_raised = False
        ref_val = obj_val = None
        try:
            ref_val = getattr(ref_obj, method_name)()
        except (NotImplementedError, AttributeError):
            ref_raised = True
        try:
            obj_val = getattr(obj, method_name)()
        except (NotImplementedError, AttributeError):
            obj_raised = True
        self.assertEqual(
            ref_raised,
            obj_raised,
            msg=f"{err_msg}: {method_name} raised/not-raised mismatch",
        )
        if not ref_raised:
            self.assertEqual(ref_val, obj_val, msg=f"{err_msg}: {method_name}")

    def _assert_descriptor_api_equal(
        self, ref_obj: Any, obj: Any, err_msg: str
    ) -> None:
        """Assert that all BaseDescriptor API methods return consistent values."""
        for method_name in [
            "get_rcut",
            "get_rcut_smth",
            "get_sel",
            "get_ntypes",
            "get_type_map",
            "get_dim_out",
            "get_dim_emb",
            "mixed_types",
            "has_message_passing",
            "need_sorted_nlist_for_lower",
            "get_env_protection",
            "get_nsel",
            "get_nnei",
        ]:
            self._assert_method_equal(ref_obj, obj, method_name, err_msg=err_msg)

    if INSTALLED_PT_EXPT:

        def test_descriptor_api(self) -> None:
            self._assert_descriptor_api_equal(
                self.init_model(self.dp_class),
                self.init_model(self.pt_expt_class),
                "NumPy and PyTorch",
            )
