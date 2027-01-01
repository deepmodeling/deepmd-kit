# SPDX-License-Identifier: LGPL-3.0-or-later
"""A component is discovered by its requested type and registers its own schema."""

import json
import subprocess
import sys
from importlib import (
    metadata,
)
from pathlib import (
    Path,
)
from unittest.mock import (
    Mock,
    patch,
)


def test_descriptor_loads_selected_component() -> None:
    """Use a fresh interpreter to exercise first use without resetting modules."""
    subprocess.run([sys.executable, __file__, "descriptor"], check=True)


def test_atomic_extension_folds_its_own_vacuum_energy() -> None:
    """An atomic extension can add a site term to a built-in descriptor."""
    import torch

    from deepmd.execution.bindings.atomic_model import (
        DPAtomicModel,
    )
    from deepmd.execution.bindings.factory import (
        get_model,
    )

    from ...cases.models.dpa4c import (
        water_model,
    )

    class SiteEnergy(DPAtomicModel):
        def _vacuum_descriptor_and_energy(self) -> tuple[torch.Tensor, torch.Tensor]:
            desc, _ = super()._vacuum_descriptor_and_energy()
            return desc, desc.new_full((self.get_ntypes(), 1), 1.25)

    params = water_model()
    model = get_model(params)
    fitting = model.get_fitting_net()
    atomic = SiteEnergy(
        model.get_descriptor(), fitting, model.get_type_map(), recorded_vacuum_ref=True
    )
    reference = fitting.vacuum_property(atomic.vacuum_descriptor())
    expected = fitting.bias_atom_e - reference.to(fitting.bias_atom_e) - 1.25
    atomic.fold_vacuum_reference()
    torch.testing.assert_close(fitting.bias_atom_e, expected)


def test_training_loads_selected_component(tmp_path: Path) -> None:
    """An entry point can supply both a descriptor and its training schema."""
    from ...cases.training.config import (
        _make_config,
        se_a_water_model,
    )

    config = _make_config(numb_steps=1, model=se_a_water_model())
    config["model"]["descriptor"]["type"] = "external_alias"
    config["model"]["info"] = {"type": "unused"}
    (tmp_path / "input.json").write_text(json.dumps(config))
    subprocess.run([sys.executable, __file__, "train"], cwd=tmp_path, check=True)
    assert (tmp_path / "model.ckpt-1.pt").is_file()


def _register_descriptor() -> None:
    from deepmd.config.arguments.descriptor import (
        descrpt_args_plugin,
        descrpt_se_a_args,
    )
    from deepmd.execution.descriptors import (
        BaseDescriptor,
    )

    # Plugin initialization can itself query a built-in class.
    @BaseDescriptor.register("external")
    class ExternalDescriptor(BaseDescriptor.get_class_by_type("se_e2_a")):
        def serialize(self) -> dict:
            return {**super().serialize(), "type": "external"}

    descrpt_args_plugin.register("external", alias=["external_alias"])(
        descrpt_se_a_args
    )


def _check_descriptor(plugin: Mock) -> None:
    import pytest
    import torch

    from deepmd.execution.descriptors import (
        BaseDescriptor,
        DescrptSeA,
    )

    # A concrete class can be constructed before the first registry lookup.
    params = {"sel": [4], "rcut": 6.0, "rcut_smth": 0.5, "exclude_types": [[0, 0]]}
    DescrptSeA(**params)
    assert BaseDescriptor.get_class_by_type("se_t") is BaseDescriptor.get_class_by_type(
        "se_e3"
    )
    plugin.load.assert_not_called()

    external = BaseDescriptor(type="external", **params)
    assert isinstance(external, DescrptSeA)
    with pytest.raises(ValueError, match="se_a"):
        BaseDescriptor.register("se_a")(type(external))
    assert BaseDescriptor.get_class_by_type("se_a") is DescrptSeA
    with pytest.raises(RuntimeError, match=r"Multiple entry points.*unused"):
        BaseDescriptor.get_class_by_type("unused")

    from deepmd.execution.bindings.factory import (
        get_model,
    )
    from deepmd.execution.bindings.models import (
        BaseModel,
    )
    from deepmd.execution.bindings.records import (
        deserialize_export_model,
        serialize_model,
    )

    # A backend-specific plugin retains its own implementation when folding
    # an isolated-atom reference and when restoring an unfused training bias.
    config = {
        "type_map": ["H"],
        "descriptor": {
            "type": "external",
            "sel": [1],
            "rcut": 6.0,
            "rcut_smth": 0.5,
            "precision": "float32",
            "seed": 5,
        },
        "fitting_net": {"type": "ener", "neuron": [4], "seed": 6, "vacuum_ref": True},
        "preset_out_bias": {"energy": {"H": 0.5}},
    }
    model = get_model(config).eval()
    with torch.inference_mode():
        restored = BaseModel.deserialize(model.serialize()).eval()
    assert type(restored.get_descriptor()) is type(external)
    device = next(model.parameters()).device
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]], dtype=torch.float64, device=device
    )
    atype = torch.zeros((1, 2), dtype=torch.int64, device=device)
    expected = model(coord, atype)
    torch.testing.assert_close(restored(coord, atype), expected)
    restored.fold_vacuum_reference()
    assert not restored.atomic_model.fitting_net.vacuum_ref
    torch.testing.assert_close(restored(coord, atype), expected)
    restored.min_nbor_dist = 0.5
    with torch.inference_mode():
        recovered = deserialize_export_model(
            serialize_model(restored, config), restore_network=True
        ).eval()
    assert recovered.atomic_model.fitting_net.vacuum_ref
    assert recovered.get_min_nbor_dist() == restored.get_min_nbor_dist()
    torch.testing.assert_close(recovered(coord, atype), expected)
    recovered.load_state_dict(model.state_dict())

    class MissingGraph(DescrptSeA):
        call_graph = BaseDescriptor.call_graph

    with pytest.raises(TypeError, match="call_graph"):
        BaseDescriptor.register("missing_graph")(MissingGraph)

    class CallOnlyOverride(DescrptSeA):
        def call(self, *args: object, **kwargs: object) -> tuple:
            return super().call(*args, **kwargs)

    with pytest.raises(TypeError, match="call_graph"):
        BaseDescriptor.register("call_only_override")(CallOnlyOverride)


def test_graph_only_descriptor_omits_explicit_slot_call() -> None:
    """A custom descriptor can implement call_graph without implementing call."""
    import numpy as np
    import pytest

    from deepmd.dpmodel.descriptor.base_descriptor import (
        BaseDescriptor,
    )
    from deepmd.dpmodel.descriptor.features import (
        GraphFeatures,
    )
    from deepmd.dpmodel.neighbor.graph import (
        NeighborGraph,
        build_neighbor_graph,
    )

    class GraphOnlyDescriptor(BaseDescriptor):
        precision = "float64"

        def get_rcut(self) -> float:
            return 4.0

        def get_rcut_smth(self) -> float:
            return 0.5

        def get_sel(self) -> list[int]:
            return [4]

        def get_ntypes(self) -> int:
            return 1

        def get_type_map(self) -> list[str]:
            return ["H"]

        def get_dim_out(self) -> int:
            return 1

        def get_dim_emb(self) -> int:
            return 1

        def mixed_types(self) -> bool:
            return True

        def has_message_passing(self) -> bool:
            return False

        def need_sorted_nlist_for_lower(self) -> bool:
            return False

        def get_env_protection(self) -> float:
            return 0.0

        def supports_full_neighbors(self) -> bool:
            return True

        def set_stat_mean_and_stddev(self, mean: object, stddev: object) -> None:
            del mean, stddev

        def get_stat_mean_and_stddev(self) -> tuple[object, object]:
            return (), ()

        def change_type_map(
            self, type_map: list[str], model_with_new_type_stat: object = None
        ) -> None:
            del type_map, model_with_new_type_stat

        def serialize(self) -> dict:
            return {"@class": "Descriptor", "type": "graph_only_test", "@version": 1}

        def call_graph(
            self,
            graph: NeighborGraph,
            atype: np.ndarray,
            *,
            type_embedding: np.ndarray | None = None,
            comm_dict: dict | None = None,
            **kwargs: object,
        ) -> GraphFeatures:
            del type_embedding, comm_dict, kwargs
            degree = np.bincount(
                graph.edge_index[1, graph.edge_mask], minlength=atype.shape[0]
            )
            return GraphFeatures(degree[:, None].astype(np.float64))

    BaseDescriptor._validate_plugin(GraphOnlyDescriptor)
    descriptor = GraphOnlyDescriptor()
    assert descriptor.supports_full_neighbors()
    assert descriptor.uses_full_neighbors()
    assert descriptor.requires_full_neighbors()
    assert not descriptor.supports_ranked_neighbors()
    assert not descriptor.uses_ranked_neighbors()
    coord = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])
    atype = np.array([[0, 0]], dtype=np.int64)
    graph = build_neighbor_graph(coord, atype, None, descriptor.get_rcut())
    features = descriptor(graph, atype.ravel())
    np.testing.assert_array_equal(features.invariant, [[1.0], [1.0]])
    with pytest.raises(NotImplementedError, match="call_graph"):
        descriptor(coord, atype, np.array([[[1], [0]]]))


if __name__ == "__main__":
    plugin = Mock()
    plugin.name = "external_alias" if sys.argv[1] == "train" else "external"
    plugin.load.side_effect = _register_descriptor
    unused = Mock()
    unused.name = "unused"
    duplicate = metadata.EntryPoint(
        name="unused", value="other_module", group="deepmd.components"
    )
    builtin = Mock()
    builtin.name = "ener"
    entry_points = metadata.entry_points

    def _discover(**kwargs: str) -> object:
        if kwargs.get("group") == "deepmd.components":
            return [plugin, unused, duplicate, builtin]
        return entry_points(**kwargs)

    with patch.object(metadata, "entry_points", _discover):
        import deepmd.execution  # noqa: F401
        from deepmd.config.input import (
            gen_json,
        )
        from deepmd.dpmodel.descriptor import DescrptSeA as NumPySeA
        from deepmd.dpmodel.descriptor.base_descriptor import (
            BaseDescriptor as NumPyDescriptor,
        )

        assert NumPyDescriptor.get_class_by_type("se_e2_a") is NumPySeA
        gen_json()
        assert "torch" not in sys.modules
        plugin.load.assert_not_called()

        if sys.argv[1] == "train":
            from deepmd.cli.main import (
                main,
            )

            main(["train", "input.json"])
        else:
            _check_descriptor(plugin)

        from deepmd.execution.bindings.models import (
            BaseModel,
            EnergyModel,
        )

        assert BaseModel.get_plugins()["ener"] is EnergyModel
        plugin.load.assert_called_once_with()
        unused.load.assert_not_called()
        builtin.load.assert_not_called()
