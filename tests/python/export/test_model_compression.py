# SPDX-License-Identifier: LGPL-3.0-or-later
"""Consistency of eager, exported and compressed model predictions."""

import copy
import os
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.neighbor.default import (
    DefaultNeighborList,
)
from deepmd.dpmodel.neighbor.exclusions import (
    PairExclusions,
)
from deepmd.dpmodel.serialization import (
    deserialize_model,
)
from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.bindings.models import (
    EnergyModel,
)
from deepmd.execution.bindings.records import (
    serialize_model,
)
from deepmd.execution.descriptors import (
    DescrptDPA1,
    DescrptSeA,
)
from deepmd.execution.geometry.batch import (
    build_batch_graph,
)
from deepmd.execution.heads import (
    EnergyFittingNet,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.export.compress import (
    compress_file,
    compress_model,
)
from deepmd.export.serialization import (
    export_model_record,
    serialize_from_file,
)
from deepmd.infer import (
    DeepPot,
)

from ...cases.data.periodic import (
    periodic_geometry,
)
from ...cases.models.bounded_descriptors import (
    DPA2_CONFIG,
)
from ...cases.seed import (
    GLOBAL_SEED,
)
from ..support.energy import (
    _assert_spin_outputs,
)


def _se_a_model() -> EnergyModel:
    descriptor = DescrptSeA(4.0, 0.5, [8, 6], seed=GLOBAL_SEED)
    fitting = EnergyFittingNet(
        2,
        descriptor.get_dim_out(),
        mixed_types=descriptor.mixed_types(),
        seed=GLOBAL_SEED,
    )
    return EnergyModel(descriptor, fitting, type_map=["O", "H"]).to(env.DEVICE).eval()


@pytest.fixture(scope="module")
def frozen_se_a(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Freeze one model carrying its measured distance among the variables."""
    path = str(tmp_path_factory.mktemp("se_a") / "frozen.pte")
    export_model_record(
        path, {"model": _se_a_model().serialize(), "@variables": {"min_nbor_dist": 0.5}}
    )
    assert serialize_from_file(path)["min_nbor_dist"] == 0.5
    return path


class TestModelCompression:
    def setup_method(self) -> None:
        self.coord, self.atype, cell = periodic_geometry([0, 0, 0, 1, 1], env.DEVICE)
        self.cell = cell.flatten(1)

    def _evaluate(self, model: EnergyModel) -> dict[str, np.ndarray]:
        coord = self.coord.clone().requires_grad_(True)
        result = model(coord, self.atype, self.cell)
        return {k: v.detach().cpu().numpy() for k, v in result.items()}

    def test_eager_tables(self) -> None:
        """The tabulated descriptor preserves derivatives and its serialized weights."""
        model = _se_a_model()
        model.min_nbor_dist = 0.5
        expected = self._evaluate(model)
        model.enable_compression(5, 0.01, 0.1, -1)
        compressed = self._evaluate(model)
        for key in ("energy", "force", "virial"):
            np.testing.assert_allclose(
                compressed[key], expected[key], atol=1e-7, err_msg=key
            )

        descriptor = model.atomic_model.descriptor
        restored = DescrptSeA.deserialize(descriptor.serialize()).to(env.DEVICE)
        assert restored.compress
        batch = build_batch_graph(
            model, "dense", self.coord, self.atype, self.cell, None
        )
        torch.testing.assert_close(
            restored.call_graph(batch.graph, batch.atype),
            descriptor.call_graph(batch.graph, batch.atype),
            rtol=1e-10,
            atol=1e-10,
        )

    @pytest.mark.usefixtures("isolated_logging")
    @pytest.mark.parametrize("suffix", [".pte", ".pt2"])
    def test_compressed_archive(
        self, frozen_se_a: str, tmp_path: Path, suffix: str
    ) -> None:
        """Both the compressed portable weights and the deployed program preserve E/F/V."""
        from deepmd.cli.main import (
            main,
        )

        output = str(tmp_path / f"compressed{suffix}")
        if suffix == ".pte":
            main(["compress", "-i", frozen_se_a, "-o", output])
        else:
            compress_file(input_file=frozen_se_a, output=output)

        record = serialize_from_file(output)
        assert record["min_nbor_dist"] == 0.5
        assert record["model"]["descriptor"]["@version"] >= 3
        assert "compress" in record["model"]["descriptor"]
        restored = EnergyModel.deserialize(record["model"]).to(env.DEVICE).eval()
        assert restored.atomic_model.descriptor.compress
        reference = self._evaluate(_se_a_model())
        tables = self._evaluate(restored)
        with DeepPot(output) as potential:
            result = potential.eval(
                self.coord.cpu().numpy(),
                self.cell.cpu().numpy(),
                self.atype[0].cpu().numpy(),
            )
        for key, prediction in zip(("energy", "force", "virial"), result, strict=True):
            for actual in (tables[key], prediction):
                np.testing.assert_allclose(
                    actual, reference[key], atol=1e-7, err_msg=key
                )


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
    model = get_model(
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
    model.to(env.DEVICE).eval()
    if kind == "dpa1":
        model.get_descriptor().select_ranked_neighbors()

    # Atoms 0 and 2 are outside the cutoff and inside the simulator's skin.
    coord = torch.tensor(
        [[[0, 0, 0], [1.1, 0, 0], [2.6, 0.1, 0]]],
        dtype=torch.float64,
        device=env.DEVICE,
        requires_grad=True,
    )
    atype = torch.tensor([[0, 1, 1]], device=env.DEVICE)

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

    reference = model(coord, atype)
    model.min_nbor_dist = 0.9
    model.enable_compression()
    assert model.get_descriptor().compress
    actual = model(coord, atype, neighbor_list=SkinList())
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
    ).to(env.DEVICE)
    model.eval()
    mean, stddev = descriptor.get_stat_mean_and_stddev()
    mean[:, :, 0] = 0.2
    stddev[:, 1] = 2.0

    # Each O loses its nearest H. The other O keeps slot one. The last H
    # retains just the H-H pair before descriptor exclusions are applied.
    coord = torch.tensor(
        [[[0, 0, 0], [1, 0, 0], [2, 0, 0], [0.95, 1.85, 0]]],
        dtype=torch.float64,
        device=env.DEVICE,
        requires_grad=True,
    )
    atype = torch.tensor([[0, 1, 0, 1]], device=env.DEVICE)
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
        result = model(coord, atype, neighbor_list=neighbors)
        torch.testing.assert_close(result["energy"], energy, rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(result["force"], force, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("bounded", [False, True])
def test_compressed_dpa1_features_match_atomic_energy(
    tmp_path: os.PathLike[str],
    bounded: bool,
) -> None:
    """Vacant attention slots must contribute identically to features and energy."""
    descriptor = DescrptDPA1(
        4.0,
        0.5,
        sel=6,
        ntypes=2,
        neuron=[4, 8],
        axis_neuron=2,
        tebd_input_mode="strip",
        smooth_type_embedding=False,
        attn=4,
        attn_layer=2,
        seed=GLOBAL_SEED,
    )
    fitting = EnergyFittingNet(
        2, descriptor.get_dim_out(), mixed_types=True, seed=GLOBAL_SEED
    )
    model = EnergyModel(descriptor, fitting, type_map=["foo", "bar"]).to(env.DEVICE)
    if bounded:
        descriptor.select_ranked_neighbors()
    model.eval()
    coords = np.array(
        [[0, 0, 0], [0.9, 0, 0], [0, 0.8, 0.1], [1, 0.9, 0], [1.8, 1.1, 0.2]]
    )
    atype = np.array([0, 0, 0, 1, 1])
    # The molecule has vacancies. Periodic images exceed the same quota.
    box = np.eye(3) * 3.5
    inputs = (
        torch.tensor(coords[None], device=env.DEVICE, requires_grad=True),
        torch.tensor(atype[None], device=env.DEVICE),
        torch.tensor(box[None], device=env.DEVICE),
    )
    reference = model(*inputs)
    path = os.path.join(tmp_path, "compressed.pte")
    compress_model(model, path)
    torch.testing.assert_close(model(*inputs), reference, rtol=1e-10, atol=1e-10)
    record = serialize_from_file(path)
    assert "min_nbor_dist" not in record
    assert record["bounded_neighbors"] is bounded
    assert record["lower_input_kind"] == "graph"
    assert record["auxiliary_tables"]
    tables = record["model"]["descriptor"]["compress"]
    np.testing.assert_array_equal(
        tables["@variables"]["type_embd_data"], descriptor.type_embd_data.cpu().numpy()
    )

    with DeepPot(path) as dp:
        results = dp.eval(coords, box, atype)
        for name, value in zip(("energy", "force", "virial"), results, strict=True):
            np.testing.assert_allclose(
                value, reference[name].detach().cpu().numpy(), rtol=1e-10, atol=1e-10
            )
        args = (coords, None, atype)
        _, atomic, _ = dp.eval_embedding(*args, dtype="native")
        np.testing.assert_allclose(atomic, dp.eval_fitting_last_layer(*args))
        energy = dp.eval(*args, atomic=True)[3]
    layer = fitting.nets[()].layers[-1]
    weight = layer.w.detach().cpu().numpy()
    bias = layer.b.detach().cpu().numpy()
    np.testing.assert_allclose(atomic @ weight + bias, energy, rtol=1e-10, atol=1e-10)


def test_compressed_dpa2_full_neighborhood() -> None:
    """RepInit tables retain all neighbors beyond both block limits."""
    config = copy.deepcopy(DPA2_CONFIG)
    config["descriptor"]["repinit"].update(nsel=2, tebd_input_mode="strip")
    config["descriptor"]["repformer"]["nsel"] = 1
    config["descriptor"]["seed"] = GLOBAL_SEED
    model = get_model(config).to(env.DEVICE).eval()
    coord = torch.tensor(
        [[[0, 0, 0], [1.2, 0.1, 0], [0.1, 1.4, 0], [1.5, 1.5, 0.1]]],
        dtype=torch.float64,
        device=env.DEVICE,
    )
    atype = torch.tensor([[0, 0, 1, 1]], device=env.DEVICE)
    reference = model(coord, atype)
    with pytest.raises(ValueError, match="min_nbor_dist"):
        model.enable_compression()
    model.min_nbor_dist = 0.5
    model.enable_compression()
    record = serialize_model(model, config)
    assert not record["bounded_neighbors"]
    actual = model(coord, atype)
    torch.testing.assert_close(actual, reference, rtol=1e-10, atol=1e-10)
    restored = deserialize_model(record)(coord.cpu().numpy(), atype.cpu().numpy())
    np.testing.assert_allclose(
        restored["energy"],
        reference["energy"].detach().cpu().numpy(),
        rtol=1e-10,
        atol=1e-10,
    )
    model.get_descriptor().compress_data[0].zero_()
    assert not torch.allclose(model(coord, atype)["energy"], actual["energy"])


def test_compressed_spin_snapshot(tmp_path: Path) -> None:
    """Check the stored spin tables and the network used by the bounded program."""
    from deepmd.config.factory import get_model as get_model_dp
    from deepmd.execution.bindings.models import (
        SpinModel,
    )

    from ...cases.models.virtual_spin import (
        SPIN_DATA,
    )

    model = (
        SpinModel.deserialize(get_model_dp(SPIN_DATA).serialize()).to(env.DEVICE).eval()
    )
    coord = torch.tensor(
        [[[0, 0, 0], [1.9, 0.2, 0], [0.6, 1.8, 0.3]]],
        dtype=torch.float64,
        device=env.DEVICE,
    )
    atype = torch.tensor([[0, 1, 0]], device=env.DEVICE)
    spin = coord.new_tensor([[[0.1, 0.2, 2], [0, 0, 0], [2, 0.2, 0]]])
    reference = model(coord, atype, spin, do_atomic_virial=True)
    assert reference["force_mag"].abs().max() > 1e-8
    path = str(tmp_path / "spin.pte")
    compress_model(model, path, min_nbor_dist=0.5)
    archive = serialize_from_file(path)
    assert archive["lower_input_kind"] == "graph"
    assert archive["bounded_neighbors"] is True
    assert archive["auxiliary_tables"]
    restored = SpinModel.deserialize(archive["model"]).to(env.DEVICE).eval()
    assert restored.backbone_model.get_descriptor().compress
    tables = restored(coord, atype, spin, do_atomic_virial=True)
    torch.testing.assert_close(tables, reference, rtol=1e-8, atol=1e-8)
    with DeepPot(path) as frozen:
        outputs = frozen.eval(
            coord.cpu().numpy(),
            None,
            atype[0].cpu().numpy(),
            spin=spin.cpu().numpy(),
            atomic=True,
        )
    _assert_spin_outputs(outputs, reference, tol=1e-8)
