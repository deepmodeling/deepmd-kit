# SPDX-License-Identifier: LGPL-3.0-or-later
from types import (
    ModuleType,
)
from typing import (
    Any,
    ClassVar,
)

import numpy as np

from deepmd.dpmodel.model.spin_graph import (
    build_spin_graph,
)
from deepmd.dpmodel.spin import (
    Spin,
)

from ...cases.data.graphs import (
    FixedNeighbors,
)
from .descriptor_cases import (
    dpa1,
    dpa2,
    dpa3,
    hybrid_triplet,
    se_pair,
    se_slots,
    se_triplet_tebd,
)
from .fitting_cases import (
    make_fitting,
)
from .model_checks import (
    ModelTestCase,
)


def energy_cases(descriptor: ModuleType) -> tuple:
    """Cover typed pairs, angular triples, attention and message passing."""
    return (
        (
            descriptor.DescrptSeA,
            se_pair,
            {
                "resnet_dt": True,
                "type_one_side": False,
                "exclude_types": [[0, 1]],
                "env_protection": 1e-2,
            },
            {"numb_param": 2},
        ),
        (descriptor.DescrptSeT, se_slots, {}, {}),
        (descriptor.DescrptSeTTebd, se_triplet_tebd, {"tebd_input_mode": "strip"}, {}),
        (
            descriptor.DescrptDPA1,
            dpa1,
            {"attn_layer": 2, "use_econf_tebd": True},
            {},
        ),
        (descriptor.DescrptDPA2, dpa2, {"repinit_tebd_input_mode": "strip"}, {}),
        (
            descriptor.DescrptDPA3,
            dpa3,
            {"add_chg_spin_ebd": True, "default_chg_spin": [5.0, 1.0]},
            {},
        ),
    )


def spin_cases(descriptor: ModuleType) -> tuple:
    """Fold virtual atoms for typed, mixed and multi-cutoff neighborhoods."""
    return (
        (descriptor.DescrptSeA, se_pair, {}, {"numb_param": 2}),
        (descriptor.DescrptDPA2, dpa2, {}, {}),
        (descriptor.DescrptHybrid, hybrid_triplet, {}, {}),
    )


class ModelTest(ModelTestCase):
    """Build models from matching descriptor and fitting inputs."""

    expected_rcut = 5.0
    expected_type_map: ClassVar[list[str]] = ["O", "H"]
    expected_aparam_nall = False
    expected_model_output_type: ClassVar[list[str]] = ["energy", "mask"]
    model_output_equivariant: ClassVar[list[str]] = []

    @classmethod
    def setUpClass(cls) -> None:
        cls.expected_sel = [46, 92]
        if cls.param[1] in (se_slots, se_triplet_tebd):
            cls.expected_sel = [i // 2 for i in cls.expected_sel]
        cls.aprec_dict = {}
        cls.rprec_dict = {}
        cls.epsilon_dict = {}
        cls.module = cls.build_model()
        cls.output_def = cls.module.translated_output_def()

    @classmethod
    def make_components(
        cls, type_map: list[str], sel: list[int], **options: Any
    ) -> tuple[Any, Any]:
        descriptor, params, descriptor_options, fitting_options = cls.param
        ds = descriptor(
            **params(
                cls.expected_rcut,
                cls.expected_rcut / 2,
                sel,
                type_map,
                **descriptor_options,
                **options,
            )
        )
        ft = make_fitting(
            cls.fitting_class,
            type_map,
            ds.get_dim_out(),
            ds.mixed_types(),
            ds.get_rotation_dim(),
            **fitting_options,
        )
        cls.expected_has_message_passing = ds.has_message_passing()
        cls.expected_sel_type = list(range(len(cls.expected_type_map)))
        cls.expected_dim_fparam = ft.get_dim_fparam()
        cls.expected_dim_aparam = ft.get_dim_aparam()
        return ds, ft

    @classmethod
    def build_model(cls) -> Any:
        ds, ft = cls.make_components(cls.expected_type_map, cls.expected_sel)
        return cls.model_class(ds, ft, type_map=cls.expected_type_map)


class SpinEnerModelTest(ModelTest):
    expected_rcut = 4.0
    expected_type_map: ClassVar[list[str]] = ["Ni", "O"]
    test_spin = True

    @classmethod
    def build_model(cls) -> Any:
        cls.epsilon_dict["test_smooth"] = 1e-6
        cls.aprec_dict["test_smooth"] = 5e-5
        if cls.param[1] in (dpa2, hybrid_triplet):
            cls.epsilon_dict["test_smooth"] = 1e-8

        spin = Spin(use_spin=[True, False], virtual_scale=[0.3140])
        type_map = cls.expected_type_map + [t + "_spin" for t in cls.expected_type_map]
        if cls.param[1] is se_pair:
            spin_sel = cls.expected_sel + cls.expected_sel
        else:
            cls.expected_sel = [i * 2 for i in cls.expected_sel]
            spin_sel = cls.expected_sel
        pair_exclude_types = spin.get_pair_exclude_types()
        ds, ft = cls.make_components(
            type_map, spin_sel, env_protection=1e-6, exclude_types=pair_exclude_types
        )
        backbone = cls.model_class(
            ds,
            ft,
            type_map=type_map,
            atom_exclude_types=spin.get_atom_exclude_types(),
            pair_exclude_types=pair_exclude_types,
        )
        return cls.spin_class(backbone_model=backbone, spin=spin)

    def _external_prediction(
        self, model: Any, inputs: dict[str, Any], neighbors: FixedNeighbors
    ) -> dict[str, np.ndarray]:
        """Expand image pairs before folding both spin sites onto their owners."""
        nf, nloc = inputs["atype"].shape
        nall = neighbors.types.shape[1]
        frame, center, slot = np.nonzero(neighbors.slots >= 0)
        image = neighbors.slots[frame, center, slot]
        edge_index = np.stack((image + frame * nall, center + frame * nall))
        owners = (neighbors.owners + np.arange(nf)[:, None] * nloc).ravel()
        spin = inputs["spin"].reshape(-1, 3)
        array = self.convert_from_numpy
        graph, types = build_spin_graph(
            model,
            array(neighbors.positions.reshape(-1, 3)),
            array(neighbors.types.ravel()),
            array(spin[owners]),
            array(np.full(nf, nall)),
            array(np.full(nf, nloc)),
            array(edge_index),
            array(np.ones(len(image), dtype=bool)),
            mapping=array(owners),
        )
        conditions = {"spin": array(spin)}
        if "aparam" in inputs:
            conditions["aparam"] = array(
                inputs["aparam"].reshape(nf * nloc, self.expected_dim_aparam)
            )
        if "fparam" in inputs:
            conditions["fparam"] = array(inputs["fparam"])
        if isinstance(types, np.ndarray):
            raw = model.forward_common_atomic_graph(graph, types, **conditions)
            output = model._translate_eager_call(raw, inputs["atype"].ravel())
        else:
            from deepmd.execution.graph import (
                GraphInputs,
            )

            prepared = GraphInputs.from_graph(
                graph, types, n_local=graph.n_local, **conditions
            )
            output = prepared.evaluate(model, {})

        result = {}
        for name, value in output.items():
            value = self.convert_to_numpy(value)
            if value is not None and self.output_def[name].atomic:
                value = value.reshape(nf, nloc, *value.shape[1:])
            result[name] = value
        return result
