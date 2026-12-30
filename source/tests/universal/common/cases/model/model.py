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

from .....common.dpmodel.graph_cases import (
    FixedNeighbors,
)
from ..descriptor.descriptor import (
    DescriptorParamDPA1,
    DescriptorParamDPA2,
    DescriptorParamDPA3,
    DescriptorParamHybridMixedTTebd,
    DescriptorParamSeA,
    DescriptorParamSeT,
    DescriptorParamSeTTebd,
    descriptor_cases,
)
from ..fitting.fitting import (
    FittingParamEnergy,
)
from .utils import (
    ModelTestCase,
)


def energy_cases(descriptor: ModuleType) -> tuple:
    """Cover typed and mixed neighborhoods and conditioned fittings."""
    return (
        *((cls, params, {}, {}) for params, cls in descriptor_cases(descriptor)),
        (
            descriptor.DescrptSeA,
            DescriptorParamSeA,
            {
                "resnet_dt": True,
                "type_one_side": False,
                "exclude_types": [[0, 1]],
                "env_protection": 1e-2,
            },
            {},
        ),
        (descriptor.DescrptSeA, DescriptorParamSeA, {}, {"numb_param": 2}),
        (
            descriptor.DescrptSeTTebd,
            DescriptorParamSeTTebd,
            {"tebd_input_mode": "strip"},
            {},
        ),
        (descriptor.DescrptDPA1, DescriptorParamDPA1, {"attn_layer": 2}, {}),
        (descriptor.DescrptDPA1, DescriptorParamDPA1, {"use_econf_tebd": True}, {}),
        (
            descriptor.DescrptDPA1,
            DescriptorParamDPA1,
            {},
            {"numb_param": 2},
        ),
        (
            descriptor.DescrptDPA2,
            DescriptorParamDPA2,
            {"repinit_use_three_body": False},
            {},
        ),
        (
            descriptor.DescrptDPA2,
            DescriptorParamDPA2,
            {"repinit_tebd_input_mode": "strip"},
            {},
        ),
        (
            descriptor.DescrptDPA3,
            DescriptorParamDPA3,
            {"add_chg_spin_ebd": True, "default_chg_spin": [5.0, 1.0]},
            {},
        ),
        (
            descriptor.DescrptDPA3,
            DescriptorParamDPA3,
            {"use_dynamic_sel": False},
            {},
        ),
        (
            descriptor.DescrptDPA3,
            DescriptorParamDPA3,
            {"use_loc_mapping": False},
            {},
        ),
    )


def spin_cases(descriptor: ModuleType) -> tuple:
    """Exercise typed and mixed virtual neighbors and atom parameters."""
    return (
        (descriptor.DescrptSeA, DescriptorParamSeA, {}, {}),
        (descriptor.DescrptDPA1, DescriptorParamDPA1, {}, {}),
        (descriptor.DescrptDPA2, DescriptorParamDPA2, {}, {}),
        (descriptor.DescrptHybrid, DescriptorParamHybridMixedTTebd, {}, {}),
        (descriptor.DescrptSeA, DescriptorParamSeA, {}, {"numb_param": 2}),
        (
            descriptor.DescrptDPA1,
            DescriptorParamDPA1,
            {},
            {"numb_param": 2},
        ),
    )


class ModelTest(ModelTestCase):
    """Build models from matching descriptor and fitting inputs."""

    expected_rcut = 5.0
    expected_type_map: ClassVar[list[str]] = ["O", "H"]
    expected_aparam_nall = False
    expected_model_output_type: ClassVar[list[str]] = ["energy", "mask"]
    model_output_equivariant: ClassVar[list[str]] = []
    fitting_params = FittingParamEnergy

    @classmethod
    def setUpClass(cls) -> None:
        cls.expected_sel = [46, 92]
        if cls.param[1] in (DescriptorParamSeT, DescriptorParamSeTTebd):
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
                len(type_map),
                cls.expected_rcut,
                cls.expected_rcut / 2,
                sel,
                type_map,
                **descriptor_options,
                **options,
            )
        )
        ft = cls.fitting_class(
            **cls.fitting_params(
                ntypes=len(type_map),
                dim_descrpt=ds.get_dim_out(),
                mixed_types=ds.mixed_types(),
                type_map=type_map,
                embedding_width=ds.get_dim_emb()
                if cls.model_output_equivariant
                else None,
                **fitting_options,
            )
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
        if cls.param[1] in (DescriptorParamDPA2, DescriptorParamHybridMixedTTebd):
            cls.epsilon_dict["test_smooth"] = 1e-8

        spin = Spin(use_spin=[True, False], virtual_scale=[0.3140])
        type_map = cls.expected_type_map + [t + "_spin" for t in cls.expected_type_map]
        if cls.param[1] is DescriptorParamSeA:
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
            from deepmd.pt_expt.execution.graph import (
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
