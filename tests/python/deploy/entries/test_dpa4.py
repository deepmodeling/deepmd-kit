# SPDX-License-Identifier: LGPL-3.0-or-later
"""Preserve physical neighborhoods, inversion and magnetic response in DPA4."""

import copy
from pathlib import (
    Path,
)

import pytest
import torch

from deepmd import (
    checkpoint,
    deploy,
    execution,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.execution.geometry.candidates import (
    build_candidates,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from tests.cases.compositions.native_spin import (
    COMBINED_CHG_SPIN_CONFIG,
    NATIVE_SPIN_CONFIG,
    build_response_model,
)
from tests.cases.data import (
    nio,
)
from tests.cases.data.spin import (
    four_atom_spin_inputs,
)
from tests.cases.model_inputs.dpa4 import (
    dpa4_model_config,
)
from tests.cases.model_inputs.parameters import (
    perturb_parameters,
)
from tests.python.deploy.entries.frames import (
    ENERGY,
    freeze_frames,
)
from tests.support.deployment.artifacts.responses import (
    assert_energy_response,
)
from tests.support.numerics.derivatives import (
    check_inversion,
)

pytestmark = [pytest.mark.cpu_ci, pytest.mark.shard_group]


@pytest.mark.parametrize(("native", "bridging"), [(False, "none"), (True, "zbl")])
def test_o3_freeze_roundtrip(
    tmp_path: Path,
    native: bool,
    bridging: str,
) -> None:
    """The graph freeze route preserves inversion through the public inference API."""
    config = copy.deepcopy(NATIVE_SPIN_CONFIG)
    if not native:
        config.pop("spin")
    config["bridging_method"] = bridging
    config["descriptor"].update(
        parity=True,
        channels=8,
        l_schedule=[1, 2],
        ffn_so3_grid=True,
        so3_readout="mlp",
        readout_layers=2,
    )
    model = build(config).to("cpu").eval()
    perturb_parameters(model, 547)
    source = tmp_path / "o3.pt"
    checkpoint.write(source, model)
    outputs = (*ENERGY, "force_mag") if native else ENERGY
    frozen = freeze_frames(source, tmp_path / "o3.pt2", outputs)
    coord, atype, spin, _ = four_atom_spin_inputs()
    xyz, types = torch.from_numpy(coord), torch.from_numpy(atype)
    conditions = {"spin": torch.from_numpy(spin)} if native else {}
    reference = forward_graph(model, xyz, types, do_atomic_virial=True, **conditions)
    original = frozen(AtomicFrames(xyz, types, conditions=conditions))
    inverted = frozen(AtomicFrames(-xyz, types, conditions=conditions))
    check_inversion(dict(original), dict(inverted))
    assert_energy_response(original, reference, outputs, atol=2e-9, rtol=2e-9)
    if native:
        assert reference["force_mag"].abs().max() > 1e-8
        torch.testing.assert_close(
            inverted["force_mag"], original["force_mag"], atol=2e-9, rtol=2e-9
        )


def test_block_cutoff_freeze_roundtrip(tmp_path: Path) -> None:
    """A compiled graph shrinks and expands its compact edge axis between blocks."""
    # The first geometry gives 10, 6 and 8 directed edges, the last gives none.
    cutoffs = [4.0, 2.5, 3.5]
    config = dpa4_model_config()
    config["descriptor"].update(
        rcut=cutoffs,
        l_schedule=[1, 1, 2],
        n_blocks=len(cutoffs),
        channels=8,
        n_radial=4,
        mixing_layers=1,
        density_floor=8.0,
        edge_norm=False,
    )
    model = build(config).to("cpu").eval()
    generator = torch.Generator().manual_seed(131)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(
                0.03
                * torch.randn(
                    parameter.shape, generator=generator, dtype=parameter.dtype
                )
            )
    source = tmp_path / "cutoffs.pt"
    checkpoint.write(source, model)
    request = execution.Request(("energy", "force", "virial"))
    cpu = torch.device("cpu")
    artifact = deploy.freeze(
        source, tmp_path / "cutoffs.pt2", entries=((request, execution.Target(cpu)),)
    )
    assert artifact.info.cutoff == max(cutoffs)
    evaluate = deploy.load(artifact.path, request=request, target=execution.Target(cpu))
    coord = torch.tensor(
        [[[0, 0, 0], [1.2, 0.3, 0.2], [3.2, 0.2, 0.4], [5.1, 0.3, 0.5]]],
        dtype=torch.float64,
    )
    atype = torch.tensor([[0, 1, 0, 1]])
    for scale in (1.0, 1.3, 4.0):
        positions = coord * scale
        reference = forward_graph(model, positions, atype)
        result = evaluate(AtomicFrames(positions, atype))
        assert_energy_response(result, reference, request.outputs, rtol=2e-9, atol=2e-9)


@pytest.mark.parametrize("bridging", ["none", "ZBL"])
def test_dpa4_checkpoint_neighborhood(tmp_path: Path, bridging: str) -> None:
    """Plain and bridged checkpoints retain every neighbor despite a small limit."""
    config = dpa4_model_config()
    config["bridging_method"] = bridging
    model = build(config).cpu().eval()
    perturb_parameters(model, 547)
    limited = copy.deepcopy(config)
    limited["descriptor"]["sel"] = 1
    narrow = build(limited).cpu().eval()
    narrow.load_state_dict(model.state_dict())
    source = tmp_path / "source.pt"
    checkpoint.write(source, narrow)
    restored = checkpoint.read(source).restore().cpu().eval()
    assert restored.get_sel() == [1]
    assert restored.atomic_model.requires_full_neighbors()
    coord, atype, *_ = four_atom_spin_inputs()
    positions, types = torch.from_numpy(coord), torch.from_numpy(atype)
    # All four sites have three neighbors in the open cell.
    assert torch.cdist(positions, positions).max() < model.get_rcut()
    actual = execution.bind(
        restored,
        execution.Request(("energy", "force")),
        execution.Target(torch.device("cpu")),
    )(AtomicFrames(positions, types))
    expected = forward_graph(model, positions, types)
    assert_energy_response(actual, expected, ("energy", "force"))


def test_native_spin_frames(tmp_path: Path) -> None:
    """Vary the shell count and moments, checking both batch order and active rows."""
    model = build_response_model(COMBINED_CHG_SPIN_CONFIG)
    source = tmp_path / "spin.pt"
    checkpoint.write(source, model)
    frozen = freeze_frames(source, tmp_path / "spin.pt2", (*ENERGY, "force_mag"))
    info = frozen.package.info
    assert info.spin_scheme == "native" and info.virtual_scale is None
    assert not info.bounded_neighbors
    assert info.type_map == tuple(NATIVE_SPIN_CONFIG["type_map"])
    assert {"spin", "charge_spin"} <= info.input_specs.keys()
    scale = torch.tensor([1.0, 1.06], dtype=torch.float64)[:, None, None]
    coord = torch.from_numpy(nio.COORDS) * scale
    cell = torch.from_numpy(nio.CELL).reshape(1, 3, 3) * scale
    spin = torch.from_numpy(nio.SPINS) * scale.new_tensor([1.0, 0.8])[:, None, None]
    types = torch.tensor(nio.ATYPES, dtype=torch.int64).repeat(2, 1)
    states = torch.tensor([[1, 2], [0, 0]], dtype=torch.int64)

    def frames(rows: list[int]) -> AtomicFrames:
        return AtomicFrames(
            coord[rows],
            types[rows],
            cell=cell[rows],
            pbc=True,
            conditions={"spin": spin[rows], "charge_spin": states[rows]},
        )

    counts = [build_candidates(frames([i]), info.cutoff)[1].numel() for i in (0, 1)]
    assert counts[0] != counts[1]
    reference = forward_graph(
        model,
        coord,
        types,
        spin=spin,
        box=cell,
        charge_spin=states,
        do_atomic_virial=True,
    )
    assert reference["force_mag"].abs().max() > 1e-6
    mixed = frozen(frames([0, 1]))
    torch.testing.assert_close(mixed.valid("force_mag"), types == 0)
    assert_energy_response(mixed, reference, (*ENERGY, "force_mag"), rtol=1e-9)
    for i in (0, 1):
        single = frozen(frames([i]))
        for name, value in single.items():
            torch.testing.assert_close(value[0], mixed[name][i], atol=1e-10, rtol=1e-9)
    states[0] = states[1]
    changed = frozen(frames([0]))
    assert (changed["energy"] - mixed["energy"][0]).abs().max() > 1e-10


def test_full_graph_low_limit(tmp_path: Path) -> None:
    """A small saved count cannot cap the actual full graph of an FP32 model."""
    config = dpa4_model_config()
    config["descriptor"].update(precision="float32", sel=8)
    config["fitting_net"]["precision"] = "float32"
    wide = build(config).cpu().eval()
    perturb_parameters(wide, 103)
    config["descriptor"]["sel"] = 1
    narrow = build(config).cpu().eval()
    narrow.load_state_dict(wide.state_dict())
    source = tmp_path / "narrow.pt"
    checkpoint.write(source, narrow)
    frozen = freeze_frames(source, tmp_path / "narrow.pt2")
    assert not frozen.package.info.bounded_neighbors
    coord, atype, *_ = four_atom_spin_inputs()
    positions, types = torch.from_numpy(coord), torch.from_numpy(atype)
    expected = forward_graph(wide, positions, types, do_atomic_virial=True)
    assert expected["force"].abs().max() > 1e-6
    actual = frozen(AtomicFrames(positions, types))
    assert_energy_response(actual, expected, rtol=1e-4, atol=1e-5)
