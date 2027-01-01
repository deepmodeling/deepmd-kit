# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
import pathlib
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd import (
    deploy,
    execution,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.checkpoint import (
    read,
    write,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.train.progress.checkpoint import (
    TrainingSource,
)
from tests.cases.compositions.long_range import (
    _batch,
    _compressible_config,
    _config,
    _fused_config,
    _mesh_boundary_model,
    _perturbed_model,
)
from tests.cases.data.periodic import (
    _periodic_case,
)
from tests.cases.model_inputs.dpa1 import (
    SMALL_DPA1_CONFIG,
)
from tests.python.deploy.entries.frames import (
    ENERGY,
    declare_local_geometry,
    freeze_frames,
)
from tests.support.deployment.artifacts.responses import (
    assert_energy_response,
    energy_value,
)

pytestmark = pytest.mark.shard_group


@pytest.mark.cpu_ci
def test_frozen_mesh_with_single_precision_positions(tmp_path: Path) -> None:
    """Two cells indistinguishable in float32 select different FFT meshes."""
    model = _mesh_boundary_model()
    request = execution.Request(("energy", "force", "virial"))
    target = execution.Target(torch.device("cpu"), geometry_dtype=torch.float32)
    positions = torch.tensor([[1, 1, 1], [3, 1, 1]], dtype=torch.float32).repeat(
        2, 1, 1
    )
    types = torch.tensor([[0, 1], [0, 1]])
    cells = torch.diag_embed(
        torch.tensor([[9, 8, 8], [9 + 2**-25, 8, 8]], dtype=torch.float64)
    )
    frames = AtomicFrames(positions, types, cell=cells, pbc=True)
    rounded = AtomicFrames(positions, types, cell=cells.float(), pbc=True)
    source = execution.bind(model, request, target)
    expected = source(frames)
    assert not torch.allclose(*expected["energy"].unbind())
    torch.testing.assert_close(
        source(rounded)["energy"], expected["energy"][:1].expand(2)
    )
    artifact = deploy.freeze(model, tmp_path / "mesh.pt2", entries=((request, target),))
    with deploy.load(artifact.path, request=request, target=target) as frozen:
        assert frozen.frame_requirements.precision == {
            "positions": "float32",
            "cell": "float64",
        }
        with pytest.raises(ValueError, match="cell requires float64"):
            frozen(rounded)
        actual = frozen(frames)
        for key in request.outputs:
            torch.testing.assert_close(actual[key], expected[key], rtol=1e-5, atol=1e-6)

    local = declare_local_geometry(artifact.path)
    with deploy.load(local, request=request, target=target) as frozen:
        with pytest.raises(ValueError, match=r"Call signature|input signature"):
            frozen(rounded)


@pytest.mark.cpu_ci
def test_frozen_mesh_per_frame(tmp_path: Path) -> None:
    """A variable-cell program preserves independent mesh choices and gradients."""
    from tests.cases.compositions.long_range import (
        _periodic_model,
    )

    model = _periodic_model("les", "pme", pme_spacing=4.5, pme_order=2).cpu()
    target = torch.device("cpu")
    request = execution.Request(("energy", "force", "virial"))
    source = execution.bind(model, request, execution.Target(target))
    package = deploy.freeze(
        model, tmp_path / "periodic.pt2", entries=((request, execution.Target(target)),)
    )
    frozen = deploy.load(package.path, request=request, target=execution.Target(target))

    # Only the 8 Å cell has no spectral modes. The other two cells share
    # an FFT shape but have distinct volumes and strain responses.
    cells = torch.diag_embed(
        torch.tensor([[8, 8, 8], [12, 8, 8], [11, 8, 8]], dtype=torch.float64)
    )
    fractional = cells.new_tensor([[1, 2, 2], [5, 2, 2]]) / 16
    types = torch.tensor([0, 1], dtype=torch.int64)

    def frames(rows: list[int]) -> AtomicFrames:
        box = cells[rows]
        return AtomicFrames(fractional @ box, types, cell=box, pbc=True)

    reference = [source(frames([i])) for i in range(len(cells))]
    for rows in ([0], [1, 0, 2], [2, 1, 0], [0]):
        actual = frozen(frames(rows))
        for key in request.outputs:
            expected = torch.cat([reference[i][key] for i in rows])
            torch.testing.assert_close(actual[key], expected, rtol=1e-10, atol=1e-10)


@pytest.mark.cpu_ci
@pytest.mark.parametrize("mode", ["fixed", "ragged"])
def test_frozen_wave_vectors_at_cutoff(tmp_path: Path, mode: str) -> None:
    """A closed sphere retains the source selection after compilation."""
    from tests.cases.compositions.long_range import (
        _periodic_model,
    )

    # Both skew lattices put ±(2, 3, 3) at the cutoff. The first
    # distinguishes contraction orders, the second inverse rounding.
    radius = 3.5134580116950636
    cells = torch.tensor(
        [[[5, 1, 1], [1, 6, 1], [1, 2, 7]], [[10, -2, 0], [-3, 8, 3], [2, 2, 6]]],
        dtype=torch.float64,
    )
    cells[1] *= 0.9696477264969344
    model = _periodic_model(
        "les", mode, boxes=cells.numpy(), kspace_tolerance=np.exp(-((radius / 2) ** 2))
    ).cpu()
    with torch.no_grad():
        model.atomic_model.long_range.kernel.log_alpha.zero_()
    positions = cells.new_tensor([[0.44, 0.58, 0.94], [1.78, 1.33, 0.65]])
    frames = AtomicFrames(
        positions.repeat(2, 1, 1),
        torch.tensor([0, 1], dtype=torch.int64),
        cell=cells,
        pbc=True,
    )
    target = execution.Target(torch.device("cpu"))
    request = execution.Request(("energy", "force", "virial"))
    expected = execution.bind(model, request, target)(frames)
    package = deploy.freeze(model, tmp_path / "waves.pt2", entries=((request, target),))
    actual = deploy.load(package.path, request=request, target=target)(frames)
    for key in request.outputs:
        torch.testing.assert_close(actual[key], expected[key], rtol=1e-10, atol=1e-10)


def _periodic_frames() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two frames of the periodic case, the second strained and shifted."""
    coord, atype, box = _periodic_case()
    strain = np.array([[1.04, 0.02, 0.0], [0.0, 0.97, 0.01], [0.03, 0.0, 1.02]])
    coord2 = np.concatenate([coord, coord @ strain.T + 0.3], axis=0)
    box2 = np.concatenate([box, box @ strain.T], axis=0)
    return coord2, np.concatenate([atype, atype], axis=0), box2


@pytest.mark.cpu_ci
def test_charge_constraint_and_exclusions(tmp_path: pathlib.Path) -> None:
    """Per-frame charge and per-atom conditions follow the correct padded rows."""
    config = _config("les")
    config["long_range"]["charge_constraint"] = {"source": "fparam", "fparam_index": 0}
    config["fitting_net"].update(numb_fparam=1, numb_aparam=1)
    config["pair_exclude_types"] = [[0, 1]]
    model = build(config).cpu().eval()
    frozen = freeze_frames(model, tmp_path / "charge.pt2")
    generator = torch.Generator().manual_seed(7)
    for seed, nloc in ((7, 6), (8, 4)):
        xyz, types = _batch(seed=seed)
        xyz, types = xyz[:, :nloc].cpu(), types[:, :nloc].cpu()
        conditions = {
            "fparam": xyz.new_tensor([[1.0], [-0.5], [2.0]]),
            "aparam": torch.rand(*types.shape, 1, dtype=xyz.dtype, generator=generator),
        }
        expected = forward_graph(model, xyz, types, do_atomic_virial=True, **conditions)
        result = frozen(AtomicFrames(xyz, types, conditions=conditions))
        assert_energy_response(result, expected)
        torch.testing.assert_close(result.valid("force"), types >= 0)


@pytest.mark.cpu_ci
@pytest.mark.parametrize(
    ("kernel", "grid_mode", "periodic"),
    [
        ("les", "ragged", "source"),
        ("sog", "fixed", "source"),
        ("les", "ragged", "pme"),
        ("sog", "fixed", "pme"),
        ("sog", "pme", "source"),
    ],
)
def test_deployed_grid(
    tmp_path: pathlib.Path, kernel: str, grid_mode: str, periodic: str
) -> None:
    """Changing to PME requires an explicit request and preserves the source grid."""
    config = _config(kernel)
    config["long_range"].update(
        periodic=True, k_grid_mode=grid_mode, pme_order=4, pme_spacing=1.2
    )
    if grid_mode == "fixed":
        config["long_range"]["k_grid_bounds"] = [2, 2, 2]
    model = build(config).cpu().eval()
    checkpoint = tmp_path / "periodic.pt"
    write(checkpoint, model)
    source = read(checkpoint).restore().cpu().eval()
    assert source.atomic_model.long_range.k_grid_mode == grid_mode
    expected = copy.deepcopy(model)
    if periodic == "pme":
        expected.atomic_model.long_range.use_mesh_evaluation()
    frozen = freeze_frames(checkpoint, tmp_path / "periodic.pt2", periodic=periodic)
    (method,) = frozen.package.info.periodic
    assert method["source"] == grid_mode
    assert method["method"] == ("pme" if periodic == "pme" else grid_mode)
    if method["method"] == "pme":
        assert method["spacing"] == 1.2 and method["order"] == 4
        assert method["channels"] == model.atomic_model.long_range.charge_net.dim_out
    if method["method"] == "fixed":
        assert method["bounds"] == (2, 2, 2)

    coord, atype, box = (torch.from_numpy(value) for value in _periodic_frames())
    for size in (1, 2):
        xyz, types, cells = coord[:size], atype[:size], box[:size]
        reference = forward_graph(
            expected, xyz, types, box=cells, do_atomic_virial=True
        )
        result = frozen(AtomicFrames(xyz, types, pbc=True, cell=cells))
        assert_energy_response(result, reference)
        if periodic == "pme":
            direct = forward_graph(source, xyz, types, box=cells)
            for name in ENERGY[:3]:
                gap = (result[name] - energy_value(direct, name)).abs()
                assert gap.max() > 1e-2, name
    cluster, types = _batch()
    frames = AtomicFrames(cluster.cpu(), types.cpu())
    reference = forward_graph(model, cluster.cpu(), types.cpu(), do_atomic_virial=True)
    assert_energy_response(frozen(frames), reference)

    training = TrainingSource.from_path(str(checkpoint), mode="finetune")
    restored, definition = training.restore_finetune_model("Default")
    assert definition["long_range"]["k_grid_mode"] == grid_mode
    assert restored.atomic_model.long_range.k_grid_mode == grid_mode
    if grid_mode == "fixed":
        assert restored.atomic_model.long_range.k_grid_bounds.tolist() == [2, 2, 2]


@pytest.mark.cpu_ci
def test_mixed_tables_restore_frame_charge(tmp_path: pathlib.Path) -> None:
    """The two tabulated terms use one charge state while the source stays dynamic."""
    attention = copy.deepcopy(SMALL_DPA1_CONFIG)
    attention["descriptor"].update(
        tebd_input_mode="strip",
        attn_layer=2,
        smooth_type_embedding=False,
        precision="float32",
    )
    attention["fitting_net"]["precision"] = "float32"
    charged = _compressible_config("les", {"source": "charge_spin"})
    charged["type_map"] = attention["type_map"]
    charged["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[0.0, 1.0])
    config = {
        "type": "linear_ener",
        "type_map": attention["type_map"],
        "models": [attention, charged],
        "weights": "mean",
    }
    reference = build(config).cpu().eval()
    checkpoint = tmp_path / "mixed.pt"
    write(checkpoint, reference)
    source = TrainingSource.from_path(str(checkpoint), mode="finetune")
    restored, _ = source.restore_finetune_model("Default")
    restored.cpu().eval()
    coord = torch.tensor([[[0, 0, 0], [1, 0, 0], [0, 1, 0]]], dtype=torch.float64)
    types = torch.tensor([[0, 1, 1]])
    neutral = forward_graph(reference, coord, types)["energy"]
    state = coord.new_tensor([[1, 2]])
    expected = forward_graph(reference, coord, types, charge_spin=state)
    assert (expected["energy"] - neutral).abs().max() > 1e-2
    torch.testing.assert_close(
        forward_graph(restored, coord, types, charge_spin=state), expected
    )
    cpu = torch.device("cpu")
    request = execution.Request(("energy", "force", "virial"))
    artifact = deploy.freeze(
        checkpoint,
        tmp_path / "mixed.pt2",
        compression="required",
        entries=((request, execution.Target(cpu)),),
        charge_spin=(1, 2),
    )
    report = artifact.info.compression
    assert tuple(report["charge_spin"]) == (1, 2)
    assert {item["function"] for item in report["tables"]} == {
        "type_embedding",
        "radial_basis",
    }
    evaluate = deploy.load(artifact.path, request=request, target=execution.Target(cpu))
    result = evaluate(AtomicFrames(coord, types))
    assert_energy_response(result, expected, request.outputs, rtol=1e-5, atol=1e-5)
    with pytest.raises(ValueError, match="fixed charge_spin"):
        evaluate(
            AtomicFrames(
                coord.repeat(2, 1, 1),
                types.repeat(2, 1),
                conditions={"charge_spin": coord.new_tensor([[1, 2], [0, 1]])},
            )
        )


@pytest.mark.cpu_ci
@pytest.mark.parametrize(
    ("kernel", "blocks", "periodic", "bridged"),
    [
        (
            "les",
            1,
            False,
            False,
        ),  # The fixed condition also constrains the total charge.
        ("sog", 1, False, True),  # Three channels and ZBL require the graph lower.
        ("sog", 1, True, False),  # Composed readout on the mesh and on a cluster.
        ("les", 2, True, True),  # Fused bridge and message passing on the mesh.
        ("sog", 2, False, False),  # Scalar SOG projection through both blocks.
    ],
)
def test_compressed_frozen_model_matches_uncompressed(
    tmp_path: pathlib.Path, kernel: str, blocks: int, periodic: bool, bridged: bool
) -> None:
    """Compression preserves the pair and learned contributions and their derivatives."""
    if blocks == 2:
        config = _fused_config(kernel, periodic, dual_block=True)
    elif kernel == "les":
        config = _compressible_config(kernel, {"source": "charge_spin"})
        config["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[0.0, 1.0])
    else:
        config = _compressible_config(kernel, constraint=None)
        config["long_range"]["periodic"] = periodic
    if periodic:
        # At 1.2 Å spacing, a 9.6 Å lattice vector needs eight points.
        # Rounding the cell to the compressed edge precision would select ten.
        config["long_range"]["pme_spacing"] = 1.2
    if bridged:
        config.update(type_map=["O", "H"], bridging_method="ZBL")
    model = _perturbed_model(config).cpu()
    reference = copy.deepcopy(model)
    if periodic:
        learned, potential = reference.atomic_model.fused_decomposition()
        assert (potential is not None) == bridged
        learned.long_range.use_mesh_evaluation()
    frozen = freeze_frames(
        model,
        tmp_path / "compressed.pt2",
        compression="required",
        periodic="pme" if periodic else "source",
    )
    assert frozen.package.info.compression is not None
    rng = np.random.default_rng(3)
    box = np.array([[[9.6, 0.0, 0.0], [0.8, 11.0, 0.0], [-0.5, 0.6, 13.0]]])
    cluster = rng.uniform(0.0, 7.0, (1, 40, 3)) + 100.0
    types = torch.from_numpy(rng.integers(0, 2, (1, 40)))
    samples = [(torch.from_numpy(cluster), None)]
    if periodic:
        positions = rng.uniform(0.0, 1.0, (1, 40, 3)) @ box[0]
        samples.append((torch.from_numpy(positions), torch.from_numpy(box)))

    tolerance = 5e-4 if blocks == 1 and not periodic else 2e-5
    for coord, cell in samples:
        expected = forward_graph(
            reference, coord, types, box=cell, do_atomic_virial=True
        )
        result = frozen(AtomicFrames(coord, types, pbc=cell is not None, cell=cell))
        assert set(result) == set(ENERGY)
        for name, value in result.items():
            target = energy_value(expected, name)
            assert target.shape == value.shape
            scale = target.abs().max()
            if blocks == 2 and name == "energy":
                # Site energies of opposite signs can cancel in the frame sum.
                scale = expected["atom_energy"].abs().sum()
            error = (value - target).abs().max()
            assert error <= tolerance * scale + 1e-5, (name, error, scale)
    if periodic:
        with pytest.raises(ValueError, match=r"volume|singular|cell"):
            frozen(AtomicFrames(coord, types, pbc=True, cell=torch.zeros_like(cell)))


@pytest.mark.cpu_ci
def test_compressing_the_descriptor_alone_is_rejected() -> None:
    """A folded descriptor and a constraint reading the condition are rejected."""
    config = _config("les", constraint={"source": "charge_spin"})
    config["descriptor"].update(
        n_radial=8,
        precision="float32",
        add_chg_spin_ebd=True,
        default_chg_spin=[0.0, 1.0],
    )
    config["fitting_net"]["precision"] = "float32"
    model = build(config).cpu().eval()
    model.atomic_model.descriptor.enable_compression(0.5)
    coord, atype = _batch()
    with pytest.raises(ValueError, match="folds the charge/spin condition"):
        forward_graph(model, coord[:1].cpu(), atype[:1].cpu())
