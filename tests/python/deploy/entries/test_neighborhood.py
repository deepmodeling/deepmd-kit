# SPDX-License-Identifier: LGPL-3.0-or-later
"""Frame order, normalized vacancies and full neighborhoods in deployed models."""

import json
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
from deepmd.deploy.loader import (
    Evaluator,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.composition.evaluation.selection import (
    EnergyModel,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from tests.cases.data.spin import (
    four_atom_spin_inputs,
)
from tests.cases.model_inputs.dpa1 import (
    DPA1_CONFIG,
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
    rewrite_manifest,
)
from tests.support.execution.atomic_energy import (
    atomic_energy_reference,
)

pytestmark = pytest.mark.cpu_ci


def test_dpa1_preserves_vacant_slots(tmp_path: Path) -> None:
    """A nonzero descriptor mean makes vacant neighbor slots observable."""
    config = deepcopy(DPA1_CONFIG)
    config["pair_exclude_types"] = [[0, 1]]
    reference = build(config).cpu().eval()
    mean, scale = reference.get_descriptor().get_stat_mean_and_stddev()
    mean.fill_(0.01)
    # An excluded nearest neighbor leaves the surviving pair in a later slot.
    mean[:, 0, :] *= 2
    scale[:, 1, :] *= 2
    # Each frame supplies its own first atom's type to vacant concat slots.
    order = np.array([[0, 1, 2, 3], [1, 0, 2, 3]])
    coord = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.11, 0.2, 0.1],
            [0.3, 1.4, 0.2],
            [1.2, 1.1, 0.8],
        ],
        dtype=np.float64,
    )[order]
    atype = np.array([0, 1, 0, 1], dtype=np.int32)[order]
    positions = torch.from_numpy(coord)
    types = torch.from_numpy(atype).long()
    expected_energy = atomic_energy_reference(reference, positions, types, None)[
        "energy_redu"
    ].numpy(force=True)
    assert abs(expected_energy[0, 0] - expected_energy[1, 0]) > 1e-6
    # Dropping vacant slots changes the energy well beyond the parity tolerance.
    full_energy = forward_graph(reference, positions, types)["energy"].numpy(force=True)
    assert np.max(np.abs(expected_energy - full_energy)) > 1e-6

    reference.restore_neighborhood(True)
    path = tmp_path / "slots.pt2"
    request = execution.Request(ENERGY[:3])
    device = torch.device("cpu")
    padded = execution.Target(device)
    candidates = execution.Target(device, "candidates")
    selected = execution.Target(device, "selected")
    artifact = deploy.freeze(
        reference,
        path,
        entries=tuple((request, t) for t in (candidates, selected, padded)),
    )
    frozen = deploy.load(
        path, request=request, target=padded, expected=artifact.identity
    )
    assert frozen.entry(False).neighbor_slots is None
    actual = frozen(AtomicFrames(positions, types))
    np.testing.assert_allclose(
        actual["energy"], expected_energy[:, 0], rtol=1e-10, atol=1e-10
    )
    # The finite differences stay on one branch of the distance ordering.
    shifts = np.eye(coord[0].size).reshape(-1, *coord.shape[1:])
    for step in (1e-4, 5e-5):
        delta = np.concatenate([shifts, -shifts]) * step
        displaced = (coord[:, None] + delta).reshape(-1, *coord.shape[1:])
        displaced_energy = (
            atomic_energy_reference(
                reference,
                torch.from_numpy(displaced),
                types.repeat_interleave(len(delta), dim=0),
                None,
            )["energy_redu"]
            .numpy(force=True)
            .reshape(len(coord), 2, -1)
        )
        expected_force = (
            (displaced_energy[:, 1] - displaced_energy[:, 0]) / (2.0 * step)
        ).reshape(coord.shape)
        np.testing.assert_allclose(
            actual["force"], expected_force, rtol=1e-10, atol=1e-10
        )
        expected_virial = expected_force.transpose(0, 2, 1) @ coord
        np.testing.assert_allclose(
            actual["virial"], expected_virial, rtol=1e-10, atol=1e-10
        )
    _check_tied_slots(reference, frozen)
    _check_selected_dimers(reference, path, selected)


def _check_tied_slots(model: EnergyModel, frozen: Evaluator) -> None:
    """An equidistant excluded hydrogen reserves its rank before masking."""
    positions = torch.tensor(
        [[[-1, 0, 0], [1, 0, 0], [0, 0, 0]], [[1, 0, 0], [-1, 0, 0], [0, 0, 0]]],
        dtype=torch.float64,
    )
    types = torch.tensor([[0, 1, 0], [1, 0, 0]])
    # Atom 2 sees atoms 0 and 1 at exactly 1 Å. Their input order determines
    # whether the surviving oxygen occupies the first or second column.
    slots = types.new_full((2, 3, sum(model.get_sel())), -1)
    slots[0, 0, 0] = slots[1, 1, 0] = 2
    slots[0, 2, 0] = 0
    slots[1, 2, 1] = 1
    atomic = model.atomic_model.forward_common_atomic(positions, types, slots)
    expected = atomic["energy"].sum(dim=(1, 2))
    actual = frozen(AtomicFrames(positions, types))
    torch.testing.assert_close(actual["energy"], expected, rtol=1e-10, atol=1e-10)


def _check_selected_dimers(
    model: EnergyModel, path: Path, target: execution.Target
) -> None:
    """Place the same periodic oxygen pair in different physical columns."""
    width = sum(model.get_sel())
    cell = torch.eye(3, dtype=torch.float64).repeat(2, 1, 1) * 14
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [13.0, 0.25, 0.5]], dtype=torch.float64
    ).repeat(2, 1, 1)
    types = torch.zeros((2, 2), dtype=torch.int64)
    frames = AtomicFrames(positions, types, pbc=True, cell=cell)

    # Unwrap the dimer explicitly. The dense atomic equations consume local
    # slots directly, independently of the deployment image and row adapters.
    unwrapped = positions.clone()
    unwrapped[:, 1] -= cell[:, 0]
    unwrapped.requires_grad_()
    slots = torch.full((2, 2, width), -1, dtype=torch.int64)
    slots[0, :, 0] = slots[1, :, 1] = torch.tensor([1, 0])
    atomic = model.atomic_model.forward_common_atomic(unwrapped, types, slots)
    energy = atomic["energy"].sum(dim=(1, 2))
    (gradient,) = torch.autograd.grad(energy.sum(), unwrapped)
    force = -gradient
    virial = force.transpose(1, 2) @ unwrapped.detach()
    assert abs(energy[0] - energy[1]) > 1e-6
    assert force[1].abs().max() > 1e-6

    source = slots.clone()
    source[1, :, 1] += 2
    shifts = torch.zeros((*slots.shape, 3), dtype=torch.int64)
    shifts[0, :, 0, 0] = shifts[1, :, 1, 0] = torch.tensor([-1, 1])
    rows = {
        "offsets": torch.arange(5) * width,
        "source": source.flatten(),
        "image_shifts": shifts.reshape(-1, 3),
    }
    request = execution.Request(ENERGY[:3])
    with deploy.load(path, request=request, target=target) as selected:
        assert selected.entry(True).neighbor_slots == (width,)
        assert set(selected.input_specs) == {"frames", *rows}
        with pytest.raises(ValueError, match="stable_ids"):
            selected(frames, **rows, stable_ids=torch.arange(2))
        for invalid in (-2, 2, types.numel()):
            malformed = rows["source"].clone()
            malformed[0] = invalid
            with pytest.raises(ValueError, match="Invalid selected rows"):
                selected(frames, **{**rows, "source": malformed})
        empty = selected(
            AtomicFrames(positions[:, :0], types[:, :0], pbc=True, cell=cell),
            offsets=rows["offsets"][:1],
            source=rows["source"][:0],
            image_shifts=rows["image_shifts"][:0],
        )
        assert empty["force"].shape == (2, 0, 3)
        torch.testing.assert_close(empty["energy"], torch.zeros_like(energy))
        torch.testing.assert_close(empty["virial"], torch.zeros_like(virial))
    with infer.open_session(path, device="cpu", neighbor_skin=0.25) as session:
        ordinary = session.prepare(outputs=ENERGY[:3])
        external = session.prepare(outputs=ENERGY[:3], target=target)
        before = ordinary(frames)
        actual = external(frames, **rows)
        after = ordinary(frames)
        for name, expected in zip(ENERGY[:3], (energy, force, virial), strict=True):
            torch.testing.assert_close(actual[name], expected, rtol=1e-10, atol=1e-10)
            for result in (before, after):
                torch.testing.assert_close(
                    result[name],
                    expected[:1].expand_as(expected),
                    rtol=1e-10,
                    atol=1e-10,
                )
    _check_slot_signatures(path, frames, rows)


def _check_slot_signatures(
    path: Path, frames: AtomicFrames, rows: dict[str, torch.Tensor]
) -> None:
    """Reject compatible tensor signatures that describe different physics."""

    def split(manifest: dict) -> None:
        for entry in manifest["entries"]:
            if entry["layout"] == "selected":
                entry["neighbor_slots"].append(0)

    def relabel(manifest: dict) -> None:
        entries = [e for e in manifest["entries"] if e["layout"] == "selected"]
        manifest["entries"] = entries
        for entry in entries:
            entry["layout"] = "candidates"
            del entry["neighbor_slots"]

    occupied = rows["source"] >= 0
    candidates = {
        "offsets": torch.arange(5),
        "source": rows["source"][occupied],
        "image_shifts": rows["image_shifts"][occupied],
    }
    request = execution.Request(ENERGY[:3])
    device = torch.device("cpu")
    for target, change, inputs in (
        (execution.Target(device, "selected"), split, rows),
        (execution.Target(device, "candidates"), relabel, candidates),
    ):
        altered = rewrite_manifest(path, path.with_name(f"{target.layout}.pt2"), change)
        with deploy.load(altered, request=request, target=target) as evaluate:
            with pytest.raises(
                ValueError, match=r"Call signature|input signature|AOTInductor neighbor"
            ):
                evaluate(frames, **inputs)


@pytest.mark.parametrize(("family", "width"), [("dpa1", 2), ("dpa4", 2), ("dpa4.5", 1)])
def test_property_neighborhood(tmp_path: Path, family: str, width: int) -> None:
    """Only the selected property is present, including its singleton channel."""
    config = deepcopy(DPA1_CONFIG) if family == "dpa1" else dpa4_model_config()
    config.pop("type", None)
    config["fitting_net"] = {
        "type": "property",
        "task_dim": width,
        "property_name": "gap",
        "neuron": [16],
        "precision": "float64",
        "seed": 1,
    }
    config["descriptor"]["sel"] = 1
    if family == "dpa4.5":
        from deepmd.dpmodel.definition.presets import (
            expand_model_preset,
        )

        config["preset"] = "dpa4.5-nano-v20261111"
        config["descriptor"] = {"sel": 1, "precision": "float64", "seed": 1}
        config = expand_model_preset(config)

    model = build(config).cpu().eval()
    if family == "dpa1":
        model.restore_neighborhood(True)
    else:
        perturb_parameters(model, 99)
    source = tmp_path / "property.pt"
    checkpoint.write(source, model)
    coord, atype, *_ = four_atom_spin_inputs()
    positions, types = torch.from_numpy(coord), torch.from_numpy(atype)
    expected = forward_graph(model, positions, types)
    isolated = forward_graph(model, positions * 20, types)
    names = ("gap", "atom_gap")
    for name in names:
        assert not torch.allclose(expected[name], isolated[name])
    path = tmp_path / "property.pt2"
    deployed = freeze_frames(source, path, names)
    assert set(deployed.entry(False).output_specs) == set(names)
    result = deployed(AtomicFrames(positions, types))
    assert result["gap"].shape == (1, width)
    assert result["atom_gap"].shape == (1, 4, width)
    torch.testing.assert_close(
        dict(result), {name: expected[name] for name in names}, rtol=1e-10, atol=1e-10
    )
    with infer.open_session(source, device="cpu") as session:
        actual = session.predict(AtomicFrames(coord, atype), outputs=names)
    for name in names:
        np.testing.assert_allclose(
            actual[name], expected[name].numpy(force=True), rtol=1e-10, atol=1e-10
        )

    if family == "dpa1":
        _check_property_reduction(tmp_path, path, coord, atype, actual["gap"])


def _check_property_reduction(
    root: Path, path: Path, coord: np.ndarray, types: np.ndarray, labels: np.ndarray
) -> None:
    """Require a reduction declaration only for a matching frame property."""
    folder = root / "set.000"
    folder.mkdir()
    np.savetxt(root / "type.raw", types.ravel(), fmt="%d")
    (root / "nopbc").touch()
    np.save(folder / "coord.npy", coord)
    np.save(folder / "gap.npy", labels)
    fitting = {"type": "property", "property_name": "gap", "task_dim": 2}
    config = {
        "model": {"fitting_net": fitting},
        "training": {"validation_data": {"systems": [str(root)]}},
    }
    script = root / "input.json"
    script.write_text(json.dumps(config))
    split = infer.DatasetSplit(script, "validation")
    report = infer.evaluate_dataset(path, split)
    assert report.metrics["rmse_property"].value == pytest.approx(0.0, abs=1e-10)
    fitting["intensive"] = True
    script.write_text(json.dumps(config))
    with pytest.raises(ValueError, match=r"gap.*intensive=True.*intensive=False"):
        infer.evaluate_dataset(path, split)
    legacy = rewrite_manifest(
        path, root / "legacy.pt2", lambda record: record.pop("intensive")
    )
    with pytest.raises(ValueError, match=r"gap.*Missing property reduction"):
        infer.evaluate_dataset(legacy, split)
    assert infer.evaluate_dataset(legacy, root).metrics == report.metrics
