# SPDX-License-Identifier: LGPL-3.0-or-later


def test_atomic_extension_folds_its_own_vacuum_energy() -> None:
    """An atomic extension can add a site term to a built-in descriptor."""
    import torch

    from deepmd.dpmodel import (
        build,
    )
    from deepmd.dpmodel.composition.terms.learned import (
        DPAtomicModel,
    )
    from tests.cases.model_inputs.dpa4c import (
        water_model,
    )

    class SiteEnergy(DPAtomicModel):
        def _vacuum_descriptor_and_energy(self) -> tuple[torch.Tensor, torch.Tensor]:
            desc, _ = super()._vacuum_descriptor_and_energy()
            return desc, desc.new_full((self.get_ntypes(), 1), 1.25)

    params = water_model()
    model = build(params)
    fitting = model.get_fitting_net()
    atomic = SiteEnergy(
        model.get_descriptor(), fitting, model.get_type_map(), recorded_vacuum_ref=True
    )
    reference = fitting.vacuum_property(atomic.vacuum_descriptor())
    expected = fitting.bias_atom_e - reference.to(fitting.bias_atom_e) - 1.25
    atomic.fold_vacuum_reference()
    torch.testing.assert_close(fitting.bias_atom_e, expected)


def test_graph_only_descriptor_omits_explicit_slot_call() -> None:
    """A custom descriptor can implement call_graph without implementing call."""
    import numpy as np
    import pytest

    from deepmd.dpmodel.descriptor.representation.backbone import (
        BaseDescriptor,
    )
    from deepmd.dpmodel.descriptor.representation.features import (
        GraphFeatures,
    )
    from deepmd.dpmodel.neighbor.local.graph import (
        NeighborGraph,
    )
    from deepmd.execution.search.dense import (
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
