# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
from copy import (
    deepcopy,
)

import pytest
import torch

from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.composition.evaluation.selection import (
    EnergyModel,
)
from deepmd.dpmodel.descriptor.dpa1.descriptor import (
    DescrptDPA1,
)
from deepmd.dpmodel.descriptor.se.se_a import (
    DescrptSeA,
)
from deepmd.dpmodel.descriptor.se.se_r import (
    DescrptSeR,
)
from deepmd.dpmodel.descriptor.se.se_t import (
    DescrptSeT,
)
from deepmd.dpmodel.fitting.heads.energy import (
    EnergyFittingNet,
)
from deepmd.dpmodel.neighbor.local.dense import (
    graph_from_dense_quartet,
)
from deepmd.dpmodel.neighbor.local.exclusions import (
    PairExclusions,
)
from deepmd.execution.geometry.batch import (
    build_batch_graph,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.execution.search.dense import (
    DefaultNeighborList,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.cases.data.periodic import (
    periodic_geometry,
)
from tests.cases.data.seed import (
    GLOBAL_SEED,
)
from tests.cases.model_inputs.dpa2 import (
    DPA2_CONFIG,
)


def _se_a_model() -> EnergyModel:
    descriptor = DescrptSeA(4.0, 0.5, [8, 6], seed=GLOBAL_SEED)
    fitting = EnergyFittingNet(
        2,
        descriptor.get_dim_out(),
        mixed_types=descriptor.mixed_types(),
        seed=GLOBAL_SEED,
    )
    model = EnergyModel(descriptor, fitting, type_map=["O", "H"])
    return model.to(default_device()).eval()


class TestModelCompression:
    def setup_method(self) -> None:
        self.coord, self.atype, cell = periodic_geometry(
            [0, 0, 0, 1, 1], default_device()
        )
        self.cell = cell.flatten(1)

    def test_eager_tables(self) -> None:
        """The tabulated descriptor preserves derivatives on a periodic cluster."""
        model = _se_a_model()
        expected = forward_graph(model, self.coord, self.atype, self.cell)
        descriptor = model.atomic_model.descriptor
        batch = build_batch_graph(
            model, "dense", self.coord, self.atype, self.cell, None
        )
        reference = descriptor.call_graph(batch.graph, batch.atype).invariant
        model.min_nbor_dist = 0.5
        model.enable_compression(5, 0.01, 0.1, -1)
        compressed = forward_graph(model, self.coord, self.atype, self.cell)
        torch.testing.assert_close(compressed, expected, rtol=0, atol=1e-10)

        features = descriptor.call_graph(batch.graph, batch.atype).invariant
        torch.testing.assert_close(features, reference, rtol=0, atol=1e-10)


@pytest.mark.parametrize(
    ("kind", "options"),
    [
        ("se_e2_a", {"axis_neuron": 2, "type_one_side": True}),
        ("se_e2_a", {"axis_neuron": 2, "type_one_side": False}),
        ("se_e2_r", {}),
        ("dpa1", {"axis_neuron": 2, "attn_layer": 0, "tebd_input_mode": "strip"}),
    ],
)
def test_unsorted_skin_neighbors(kind: str, options: dict) -> None:
    """Compressed moments retain real neighbors after padding and skin entries."""
    model = build(
        {
            "type_map": ["O", "H"],
            "descriptor": {
                "type": kind,
                "rcut": 2.0,
                "rcut_smth": 0.5,
                "sel": 4 if kind == "dpa1" else [2, 2],
                "neuron": [4, 8],
                "seed": GLOBAL_SEED,
                **options,
            },
            "fitting_net": {"neuron": [4], "seed": GLOBAL_SEED},
        }
    )
    model.to(default_device()).eval()
    if kind == "dpa1":
        model.get_descriptor().select_ranked_neighbors()

    # Atoms 0 and 2 are outside the cutoff and inside the simulator's skin.
    coord = torch.tensor(
        [[[0, 0, 0], [1.1, 0, 0], [2.6, 0.1, 0]]],
        dtype=torch.float64,
        device=default_device(),
        requires_grad=True,
    )
    atype = torch.tensor([[0, 1, 1]], device=default_device())

    class SkinList(DefaultNeighborList):
        def build(
            self,
            coord: torch.Tensor,
            atype: torch.Tensor,
            box: torch.Tensor | None,
            rcut: float,
            sel: list[int],
            *,
            pair_excl: PairExclusions | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            rows = atype.new_tensor([[[-1, 2, 1, -1], [-1, 2, 0, -1], [-1, 0, 1, -1]]])
            return coord, atype, rows, atype.new_tensor([[0, 1, 2]])

    reference = forward_graph(model, coord, atype)
    model.min_nbor_dist = 0.9
    model.enable_compression()
    assert model.get_descriptor().compress
    actual = forward_graph(model, coord, atype, neighbor_list=SkinList())
    for key in ("energy", "force"):
        torch.testing.assert_close(actual[key], reference[key], rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("descriptor_exclusion", [False, True])
def test_compressed_dpa1_excluded_slots(descriptor_exclusion: bool) -> None:
    """A model exclusion retains the same slot statistics after tabulation."""
    descriptor = DescrptDPA1(
        4.0,
        0.5,
        sel=2,
        ntypes=2,
        neuron=[4, 8],
        axis_neuron=2,
        tebd_input_mode="strip",
        attn_layer=0,
        exclude_types=[(1, 1)] if descriptor_exclusion else [],
        seed=GLOBAL_SEED,
    )
    descriptor.select_ranked_neighbors()
    fitting = EnergyFittingNet(
        2, descriptor.get_dim_out(), mixed_types=True, seed=GLOBAL_SEED
    )
    model = EnergyModel(
        descriptor, fitting, type_map=["O", "H"], pair_exclude_types=[[0, 1]]
    ).to(default_device())
    model.eval()
    mean, stddev = descriptor.get_stat_mean_and_stddev()
    mean[:, :, 0] = 0.2
    stddev[:, 1] = 2.0

    # Each O loses its nearest H. The other O keeps slot one. The last H
    # retains just the H-H pair before descriptor exclusions are applied.
    coord = torch.tensor(
        [[[0, 0, 0], [1, 0, 0], [2, 0, 0], [0.95, 1.85, 0]]],
        dtype=torch.float64,
        device=default_device(),
        requires_grad=True,
    )
    atype = torch.tensor([[0, 1, 0, 1]], device=default_device())
    rows = atype.new_tensor([[[-1, 2], [-1, -1], [-1, 0], [1, -1]]])
    invariant, rotation, *_ = descriptor(coord, atype, rows)
    energy = fitting(invariant, atype, gr=rotation)["energy"].sum(dim=1)
    force = -torch.autograd.grad(energy.sum(), coord)[0]
    if descriptor_exclusion:
        assert not force[0, -1].any()
    else:
        assert force[0, -1].norm() > 1e-6
    descriptor.enable_compression(0.5)
    for neighbors in (None, DefaultNeighborList()):
        result = forward_graph(model, coord, atype, neighbor_list=neighbors)
        torch.testing.assert_close(result["energy"], energy, rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(result["force"], force, rtol=1e-10, atol=1e-10)


def test_compressed_dpa2_full_neighborhood() -> None:
    """RepInit tables retain all neighbors beyond both block limits."""
    config = copy.deepcopy(DPA2_CONFIG)
    config["descriptor"]["repinit"].update(nsel=2, tebd_input_mode="strip")
    config["descriptor"]["repformer"]["nsel"] = 1
    config["descriptor"]["seed"] = GLOBAL_SEED
    model = build(config).to(default_device()).eval()
    coord = torch.tensor(
        [[[0, 0, 0], [1.2, 0.1, 0], [0.1, 1.4, 0], [1.5, 1.5, 0.1]]],
        dtype=torch.float64,
        device=default_device(),
    )
    atype = torch.tensor([[0, 0, 1, 1]], device=default_device())
    reference = forward_graph(model, coord, atype)
    with pytest.raises(ValueError, match="min_nbor_dist"):
        model.enable_compression()
    model.min_nbor_dist = 0.5
    model.enable_compression()
    assert model.get_descriptor().uses_full_neighbors()
    actual = forward_graph(model, coord, atype)
    torch.testing.assert_close(actual, reference, rtol=1e-10, atol=1e-10)
    model.get_descriptor().compress_data[0].zero_()
    assert not torch.allclose(
        forward_graph(model, coord, atype)["energy"], actual["energy"]
    )


def _attention_model(attn_layer: int) -> EnergyModel:
    model = build(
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
    return model.to(default_device()).eval()


def test_angular_table_slots_round_trip() -> None:
    """The triangular network layout survives an independent portable restore."""
    source = DescrptSeT(
        4.0, 3.5, [1, 1], neuron=[4, 8], precision="float32", seed=GLOBAL_SEED
    ).to(default_device())
    frozen = deepcopy(source).eval()
    frozen.enable_compression(1.0)
    assert not source.compress
    names = dict(source.named_parameters()).keys()
    assert dict(frozen.named_parameters()).keys() == names
    restored = DescrptSeT.deserialize(frozen.serialize())
    expected = dict(frozen.named_buffers())
    actual = dict(restored.named_buffers())
    for slot in range(4):
        for name in ("compress_data", "compress_info"):
            key = f"{name}.{slot}"
            torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)
            assert actual[key].dtype == torch.float32
            if actual[key].numel():
                assert actual[key].data_ptr() != expected[key].data_ptr()
        assert actual[f"compress_info.{slot}"].is_cpu
        assert (actual[f"compress_data.{slot}"].numel() == 0) == (slot == 1)


class TestRadialTables:
    def setup_method(self) -> None:
        self.coord = torch.tensor(
            [[[0, 0, 0], [1.2, 0.1, 0], [0.1, 1.4, 0], [1.5, 1.5, 0.1]]],
            dtype=torch.float64,
            device=default_device(),
        )
        self.atype = torch.tensor([[0, 0, 1, 1]], device=default_device())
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
    def test_radial_descriptor_tables(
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
        descriptor.to(default_device()).eval()
        expected = descriptor(self.coord, self.atype, self.nlist)
        compressed = deepcopy(descriptor)
        compressed.enable_compression(1.0, 5, 0.001, 0.01, -1)
        assert compressed.compress and not descriptor.compress
        if isinstance(descriptor, DescrptDPA1):
            assert compressed.geo_compress and not descriptor.geo_compress
        actual = compressed(self.coord, self.atype, self.nlist)
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-10)
        restored = type(descriptor).deserialize(compressed.serialize()).eval()
        reopened = restored(self.coord, self.atype, self.nlist)
        torch.testing.assert_close(reopened, expected, rtol=0, atol=1e-10)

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
        ).to(default_device())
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
        ).to(default_device())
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
        reference = forward_graph(model, self.coord, self.atype)
        with pytest.raises(ValueError, match="min_nbor_dist"):
            model.enable_compression()
        assert not model.get_descriptor().compress
        model.min_nbor_dist = 0.5
        model.enable_compression()
        observed = forward_graph(model, self.coord, self.atype)
        torch.testing.assert_close(observed, reference, rtol=0, atol=1e-10)

    def test_compression_preserves_full_neighborhood(self) -> None:
        """Precomputed gates retain all three keys without a radial statistic."""
        model = _attention_model(2)
        full = forward_graph(model, self.coord, self.atype)
        bounded = deepcopy(model)
        bounded.restore_neighborhood(True)
        limited = forward_graph(bounded, self.coord, self.atype)
        assert not torch.allclose(full["energy"], limited["energy"])

        model.enable_compression()
        assert model.get_descriptor().compress
        observed = forward_graph(model, self.coord, self.atype)
        torch.testing.assert_close(observed["energy"], full["energy"], rtol=0, atol=0)
        # Changing the stored gates must affect full-neighborhood predictions.
        model.get_descriptor().type_embd_data.zero_()
        perturbed = forward_graph(model, self.coord, self.atype)
        assert not torch.allclose(perturbed["energy"], observed["energy"])
