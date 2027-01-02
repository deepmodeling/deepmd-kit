# SPDX-License-Identifier: LGPL-3.0-or-later
from copy import (
    deepcopy,
)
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
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.deploy.compression import (
    compress,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.composition.evaluation.selection import (
    EnergyModel,
)
from deepmd.dpmodel.descriptor.dpa1.descriptor import (
    DescrptDPA1,
)
from deepmd.dpmodel.fitting.heads.energy import (
    EnergyFittingNet,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.execution.kernels.graph.tabulation import (
    tabulate_points,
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
from tests.cases.model_inputs.dpa1 import (
    SMALL_DPA1_CONFIG,
)
from tests.python.deploy.entries.frames import (
    ENERGY,
    freeze_frames,
)
from tests.support.deployment.artifacts.responses import (
    assert_energy_response,
)


def _embedding_model(*, attention: int = 0) -> torch.nn.Module:
    config = deepcopy(SMALL_DPA1_CONFIG)
    config["descriptor"].update(tebd_input_mode="strip", attn_layer=attention)
    return build(config).eval().requires_grad_(False)


@pytest.mark.cpu_ci
def test_spline_coefficient_controls_energy_and_force() -> None:
    """A slope perturbation changes one interval and its physical derivatives."""
    model = _embedding_model()
    model.min_nbor_dist = 0.5
    compress(model, mode="required")
    descriptor = model.get_descriptor()
    types = torch.tensor([[0, 1], [1, 0]])
    radius = 1.0 / 0.703

    def evaluate(shift: float = 0.0, strain: float = 0.0) -> dict:
        pos = torch.zeros((2, 2, 3), dtype=torch.float64)
        pos[:, 1, 0] = torch.tensor([radius + shift, 1.0 / 0.733], dtype=pos.dtype)
        cell = torch.eye(3, dtype=pos.dtype).repeat(2, 1, 1) * 12
        pos[..., 0] *= 1 + strain
        cell[..., 0] *= 1 + strain
        return forward_graph(model, pos, types, box=cell)

    def probe() -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.tensor([0.703, 0.733], dtype=torch.float64, requires_grad=True)
        value = tabulate_points(descriptor.compress_data, descriptor.compress_info, x)
        return value[:, 0], torch.autograd.grad(value[:, 0].sum(), x)[0]

    before = evaluate()
    value, slope = probe()
    descriptor.compress_data[0][70, 1] += 1
    perturbed, gradient = probe()
    torch.testing.assert_close(perturbed - value, value.new_tensor([0.003, 0.0]))
    torch.testing.assert_close(gradient - slope, slope.new_tensor([1.0, 0.0]))
    after = evaluate()
    assert abs(float((after["energy"] - before["energy"])[0, 0].detach())) > 1e-8
    torch.testing.assert_close(after["energy"][1], before["energy"][1])
    h = 1e-5
    force = (evaluate(-h)["energy"] - evaluate(h)["energy"]) / (2 * h)
    virial = (evaluate(strain=-h)["energy"] - evaluate(strain=h)["energy"]) / (2 * h)
    torch.testing.assert_close(
        force[0, 0], after["force"][0, 1, 0], rtol=1e-7, atol=1e-9
    )
    torch.testing.assert_close(
        virial[:, 0], after["virial"][:, 0], rtol=1e-7, atol=1e-9
    )


class TestModelCompression:
    def setup_method(self) -> None:
        self.coord, self.atype, cell = periodic_geometry(
            [0, 0, 0, 1, 1], default_device()
        )
        self.cell = cell.flatten(1)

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
            assert_energy_response(
                actual, reference, request.outputs, rtol=1e-7, atol=1e-7
            )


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
    assert_energy_response(deployed(periodic), reference, ENERGY[:3])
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


@pytest.mark.cpu_ci
def test_compressed_spin_snapshot(tmp_path: Path) -> None:
    """Verify site tables and magnetic response on the bounded graph program."""
    from tests.cases.compositions.virtual_spin import (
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
    assert_energy_response(
        actual, reference, (*ENERGY, "force_mag"), rtol=1e-8, atol=1e-8
    )
