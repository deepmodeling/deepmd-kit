# SPDX-License-Identifier: LGPL-3.0-or-later
"""Consistency of eager, exported and compressed model predictions."""

import copy
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd import (
    checkpoint,
    deploy,
    execution,
    infer,
)
from deepmd.deploy.compression import (
    compress,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.composition import (
    EnergyModel,
)
from deepmd.dpmodel.descriptor import (
    DescrptDPA1,
    DescrptSeA,
)
from deepmd.dpmodel.fitting import (
    EnergyFittingNet,
)
from deepmd.dpmodel.neighbor.default import (
    DefaultNeighborList,
)
from deepmd.dpmodel.neighbor.exclusions import (
    PairExclusions,
)
from deepmd.execution.geometry.batch import (
    build_batch_graph,
)
from deepmd.execution.programs.graph import (
    forward_graph,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.structures import (
    AtomicFrames,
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
from .frames import (
    ENERGY,
    assert_frame_outputs,
    freeze_frames,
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


class TestModelCompression:
    def setup_method(self) -> None:
        self.coord, self.atype, cell = periodic_geometry([0, 0, 0, 1, 1], env.DEVICE)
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

    @pytest.mark.cpu_ci
    @pytest.mark.usefixtures("isolated_logging")
    def test_compressed_archive(self, tmp_path: Path) -> None:
        """Freeze from saved distance statistics and evaluate the compiled tables."""
        from deepmd.cli.main import (
            main,
        )
        from deepmd.deploy.package import (
            inspect,
        )

        config = {
            "type_map": ["O", "H"],
            "descriptor": {
                "type": "se_e2_a",
                "rcut": 4.0,
                "rcut_smth": 0.5,
                "sel": [8, 6],
                "neuron": [4, 8],
                "axis_neuron": 2,
                "seed": GLOBAL_SEED,
            },
            "fitting_net": {"neuron": [8], "seed": GLOBAL_SEED},
        }
        model = build(config).cpu().eval()
        model.min_nbor_dist = 0.5
        source = tmp_path / "source.pt"
        checkpoint.write(source, model)
        original = source.read_bytes()
        output = tmp_path / "compressed.pt2"
        main(["freeze", "-c", str(source), "--compress", "-o", str(output)])
        assert source.read_bytes() == original
        compression = inspect(output).compression
        assert compression is not None
        assert compression["minimum_distance"] == {
            "source": "checkpoint",
            "value": 0.5,
            "unit": "Å",
        }
        tables = compression["tables"]
        assert len(tables) == 2
        assert all(t["function"] == "radial_embedding" for t in tables)
        request = execution.Request(("energy", "atom_energy", "force", "virial"))
        evaluate = deploy.load(
            output, request=request, target=execution.Target(torch.device("cpu"))
        )
        coord, types = self.coord.cpu(), self.atype.cpu()
        for box in (None, self.cell.cpu().reshape(-1, 3, 3)):
            frames = AtomicFrames(coord, types, pbc=box is not None, cell=box)
            reference = forward_graph(model, coord, types, box)
            actual = evaluate(frames)
            for name in request.outputs:
                torch.testing.assert_close(
                    actual[name],
                    reference[name].reshape_as(actual[name]),
                    rtol=1e-7,
                    atol=1e-7,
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
        result = forward_graph(model, coord, atype, neighbor_list=neighbors)
        torch.testing.assert_close(result["energy"], energy, rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(result["force"], force, rtol=1e-10, atol=1e-10)


@pytest.mark.cpu_ci
@pytest.mark.parametrize("bounded", [False, True])
def test_compressed_dpa1_features_match_atomic_energy(
    bounded: bool, tmp_path: Path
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
    model = EnergyModel(descriptor, fitting, type_map=["foo", "bar"]).cpu()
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
        torch.tensor(coords[None], device="cpu", requires_grad=True),
        torch.tensor(atype[None], device="cpu"),
        torch.tensor(box[None], device="cpu"),
    )
    reference = forward_graph(model, *inputs)
    deployed = freeze_frames(
        model, tmp_path / "attention.pt2", ENERGY[:3], compression="required"
    )
    report = deployed.package.info.compression
    assert report["minimum_distance"] is None
    assert [t["function"] for t in report["tables"]] == ["type_embedding"]
    assert deployed.package.info.bounded_neighbors is bounded
    periodic = AtomicFrames(inputs[0], inputs[1], pbc=True, cell=inputs[2])
    assert_frame_outputs(deployed(periodic), reference)
    # Source features and tabulated attention must agree after the final projection.
    assert not descriptor.compress
    with infer.open_session(model, device="cpu") as session:
        batch = session.predict(
            AtomicFrames(coords, atype),
            outputs=("atom_energy",),
            features=("atomic_feature",),
        )
    atomic = batch.features["atomic_feature"]
    layer = fitting.nets[()].layers[-1]
    projected = atomic @ layer.w.numpy(force=True) + layer.b.numpy(force=True)
    np.testing.assert_allclose(
        projected[..., 0], batch.outputs["atom_energy"], rtol=1e-10, atol=1e-10
    )
    compress(model, mode="required")
    energy = forward_graph(model, *inputs[:2])["atom_energy"].numpy(force=True)
    np.testing.assert_allclose(projected, energy, rtol=1e-10, atol=1e-10)


def test_compressed_dpa2_full_neighborhood() -> None:
    """RepInit tables retain all neighbors beyond both block limits."""
    config = copy.deepcopy(DPA2_CONFIG)
    config["descriptor"]["repinit"].update(nsel=2, tebd_input_mode="strip")
    config["descriptor"]["repformer"]["nsel"] = 1
    config["descriptor"]["seed"] = GLOBAL_SEED
    model = build(config).to(env.DEVICE).eval()
    coord = torch.tensor(
        [[[0, 0, 0], [1.2, 0.1, 0], [0.1, 1.4, 0], [1.5, 1.5, 0.1]]],
        dtype=torch.float64,
        device=env.DEVICE,
    )
    atype = torch.tensor([[0, 0, 1, 1]], device=env.DEVICE)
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


@pytest.mark.cpu_ci
def test_compressed_spin_snapshot(tmp_path: Path) -> None:
    """Verify site tables and magnetic response on the bounded graph program."""
    from ...cases.models.virtual_spin import (
        SPIN_DATA,
    )

    model = build(SPIN_DATA).cpu().eval()
    coord = torch.tensor(
        [[[0, 0, 0], [1.9, 0.2, 0], [0.6, 1.8, 0.3]]],
        dtype=torch.float64,
        device="cpu",
    )
    atype = torch.tensor([[0, 1, 0]], device="cpu")
    spin = coord.new_tensor([[[0.1, 0.2, 2], [0, 0, 0], [2, 0.2, 0]]])
    reference = forward_graph(model, coord, atype, spin=spin, do_atomic_virial=True)
    assert reference["force_mag"].abs().max() > 1e-8
    model.min_nbor_dist = 0.5
    deployed = freeze_frames(
        model,
        tmp_path / "spin.pt2",
        (*ENERGY, "force_mag"),
        compression="required",
    )
    info = deployed.package.info
    assert info.compression["minimum_distance"]["value"] == 0.5
    assert info.spin_scheme == "virtual"
    assert info.virtual_scale == tuple(model.spin.get_virtual_scale_mask().tolist())
    actual = deployed(AtomicFrames(coord, atype, conditions={"spin": spin}))
    torch.testing.assert_close(actual.valid("force_mag"), reference["mask_mag"][..., 0])
    assert_frame_outputs(actual, reference, rtol=1e-8, atol=1e-8)
