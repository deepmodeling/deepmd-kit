# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tabulation on explicit slots, vacancies and full attention neighborhoods."""

import pytest
import torch

from deepmd.dpmodel.neighbor.graph import (
    graph_from_dense_quartet,
)
from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.bindings.models import (
    EnergyModel,
)
from deepmd.execution.bindings.records import (
    deserialize_export_model,
    serialize_model,
)
from deepmd.execution.descriptors import (
    DescrptDPA1,
    DescrptSeA,
    DescrptSeR,
)
from deepmd.execution.runtime import (
    env,
)


def _attention_model(attn_layer: int) -> EnergyModel:
    model = get_model(
        {
            "type_map": ["O", "H"],
            "descriptor": {
                "type": "se_atten",
                "rcut": 4.0,
                "rcut_smth": 0.5,
                "sel": 2,
                "neuron": [4, 8],
                "axis_neuron": 2,
                "tebd_input_mode": "strip",
                "attn": 4,
                "attn_layer": attn_layer,
                "seed": 3,
            },
            "fitting_net": {"type": "ener", "neuron": [8, 8], "seed": 3},
        }
    )
    return model.to(env.DEVICE).eval()


class TestRadialTables:
    def setup_method(self) -> None:
        self.coord = torch.tensor(
            [[[0, 0, 0], [1.2, 0.1, 0], [0.1, 1.4, 0], [1.5, 1.5, 0.1]]],
            dtype=torch.float64,
            device=env.DEVICE,
        )
        self.atype = torch.tensor([[0, 0, 1, 1]], device=env.DEVICE)
        self.nlist = self.atype.new_tensor([[[1, 2], [0, 2], [0, 3], [0, 2]]])

    @pytest.mark.parametrize(
        ("family", "one_side", "exclude"),
        [
            ("se-a", True, False),
            ("se-a", True, True),
            ("se-a", False, False),
            ("se-a", False, True),
            ("se-r", True, False),
            ("dpa1", True, False),
            ("dpa1", False, False),
        ],
    )
    def test_radial_descriptor_round_trip(
        self, family: str, one_side: bool, exclude: bool
    ) -> None:
        """Preserve every slot output of the uncompressed embedding network."""
        options = {"neuron": [4, 8], "precision": "float64", "seed": 1234}
        if family == "se-a":
            descriptor = DescrptSeA(
                4.0,
                3.5,
                [1, 1],
                axis_neuron=2,
                type_one_side=one_side,
                exclude_types=[(0, 1)] if exclude else [],
                **options,
            )
        elif family == "se-r":
            descriptor = DescrptSeR(4.0, 3.5, [1, 1], **options)
        else:
            descriptor = DescrptDPA1(
                4.0,
                3.5,
                sel=2,
                ntypes=2,
                axis_neuron=2,
                tebd_dim=4,
                tebd_input_mode="strip",
                attn_layer=0,
                type_one_side=one_side,
                **options,
            )
        descriptor.to(env.DEVICE).eval()
        expected = descriptor(self.coord, self.atype, self.nlist)
        cls = type(descriptor)
        compressed = cls.deserialize(descriptor.serialize()).to(env.DEVICE).eval()
        compressed.enable_compression(1.0, 5, 0.001, 0.01, -1)
        assert compressed.compress and not descriptor.compress
        if isinstance(descriptor, DescrptDPA1):
            assert compressed.geo_compress and not descriptor.geo_compress
        record = compressed.serialize()
        assert record["@version"] == 3 and "compress" in record
        restored = cls.deserialize(record).to(env.DEVICE).eval()
        assert restored.compress
        for module in (compressed, restored):
            actual = module(self.coord, self.atype, self.nlist)
            torch.testing.assert_close(actual, expected, rtol=0, atol=1e-10)

    def test_se_a_graph_vacancies(self) -> None:
        """An empty slot is normalized, while an excluded pair is masked."""
        descriptor = DescrptSeA(
            4.0,
            3.5,
            [1, 1],
            neuron=[4, 8],
            axis_neuron=2,
            type_one_side=False,
            exclude_types=[(0, 1)],
            precision="float64",
            seed=1234,
        ).to(env.DEVICE)
        descriptor.davg[..., 0] = 0.25
        self.nlist[0, 0] = -1
        graph, types = graph_from_dense_quartet(
            self.coord, self.atype, self.nlist, None
        )
        expected = descriptor(self.coord, self.atype, self.nlist)
        for compressed in (False, True):
            if compressed:
                descriptor.enable_compression(1.0)
            result = descriptor.call_graph(graph, types)
            torch.testing.assert_close(
                (result.invariant, result.rot_mat),
                (expected[0][0], expected[1][0]),
                rtol=0,
                atol=1e-10,
            )

    @pytest.mark.parametrize("mean", [0.25, -2.0, 3.0])
    def test_se_r_compression_with_excluded_species(self, mean: float) -> None:
        """Tables cover normalized vacant slots and zero-valued excluded pairs."""
        nlist = self.nlist[..., :1]
        nlist[:, 0, :] = -1
        graph, types = graph_from_dense_quartet(self.coord, self.atype, nlist, None)
        descriptor = DescrptSeR(
            4.0,
            3.5,
            [1, 0],
            neuron=[4, 8],
            exclude_types=[(0, 0), (0, 1)],
            seed=1234,
        ).to(env.DEVICE)
        descriptor.davg.fill_(mean)
        expected = descriptor(self.coord, self.atype, nlist)[0]
        assert not torch.allclose(expected[0, 0], expected[0, 1])
        descriptor.enable_compression(1.0)
        actual = descriptor(self.coord, self.atype, nlist)[0]
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-10)
        graph_value = descriptor.call_graph(graph, types).invariant
        torch.testing.assert_close(graph_value, expected[0], rtol=0, atol=1e-10)

    def test_missing_radial_distance_is_retryable(self) -> None:
        """A missing table domain leaves the embedding networks intact."""
        model = _attention_model(0)
        reference = model(self.coord, self.atype)
        with pytest.raises(ValueError, match="min_nbor_dist"):
            model.enable_compression()
        assert "compress" not in model.serialize()["descriptor"]
        model.min_nbor_dist = 0.5
        model.enable_compression()
        observed = model(self.coord, self.atype)
        torch.testing.assert_close(observed, reference, rtol=0, atol=1e-10)

    def test_compression_preserves_full_neighborhood(self) -> None:
        """Precomputed gates retain all three keys without a radial statistic."""
        model = _attention_model(2)
        full = model(self.coord, self.atype)
        record = serialize_model(model, None)
        assert not record["bounded_neighbors"]
        bounded = deserialize_export_model({**record, "bounded_neighbors": True})
        limited = bounded.to(env.DEVICE).eval()(self.coord, self.atype)
        assert not torch.allclose(full["energy"], limited["energy"])

        model.enable_compression()
        direct = model(self.coord, self.atype)
        torch.testing.assert_close(direct["energy"], full["energy"], rtol=0, atol=0)
        restored = deserialize_export_model(serialize_model(model, None))
        restored.to(env.DEVICE).eval()
        assert restored.get_descriptor().compress
        observed = restored(self.coord, self.atype)
        torch.testing.assert_close(observed["energy"], full["energy"], rtol=0, atol=0)
        # Changing the stored gates must affect full-neighborhood predictions.
        restored.get_descriptor().type_embd_data.zero_()
        perturbed = restored(self.coord, self.atype)
        assert not torch.allclose(perturbed["energy"], observed["energy"])
