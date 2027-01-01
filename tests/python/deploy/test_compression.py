# SPDX-License-Identifier: LGPL-3.0-or-later
"""Physical domains, electronic conditions and response of deployment tables."""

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

from deepmd.deploy.compression import (
    compress,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.execution.kernels.tabulation import (
    tabulate_points,
)
from deepmd.execution.programs.graph import (
    forward_graph,
)
from tests.cases.data.columns import (
    write_system,
)
from tests.cases.data.lmdb import (
    training_array,
    training_frame,
    write_mixed_lmdb,
)
from tests.cases.models.bounded_descriptors import (
    se_e2_a_child,
)
from tests.cases.models.dpa1 import (
    SMALL_DPA1_CONFIG,
)
from tests.cases.models.dpa3 import (
    deployment_config,
)
from tests.cases.models.dpa4c import (
    activate_blocks,
)
from tests.python.support.long_range import (
    _compressible_config,
)

pytestmark = pytest.mark.cpu_ci


def _embedding_model(*, attention: int = 0) -> torch.nn.Module:
    config = deepcopy(SMALL_DPA1_CONFIG)
    config["descriptor"].update(tebd_input_mode="strip", attn_layer=attention)
    return build(config).eval().requires_grad_(False)


def test_lmdb_full_domain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The unique closest eligible pair is beyond the first 2,000 rows."""
    monkeypatch.chdir(tmp_path)
    pair = training_frame(2, 1)

    def frame(distance: float) -> dict:
        return {
            **pair,
            "coords": training_array(np.array([[0.0, 0, 0], [distance, 0, 0]])),
        }

    # The closest pair is also outside the 2,000-row seeded survey.
    frames = [frame(1.0)] * 2610
    frames[2000] = frame(0.5)
    frames[0] = {**frame(0.125), "frame_mask": 0}
    triple = training_frame(3, 2)
    triple["coords"] = training_array(np.array([[0.0, 0, 0], [0.25, 0, 0], [2, 0, 0]]))
    write_mixed_lmdb("pairs.lmdb", [2] * len(frames) + [3], [*frames, triple])
    data = {"systems": ["pairs.lmdb"], "batch_size": "filter:2", "min_pair_dist": 0.6}
    data["auto_prob"] = "irrelevant-to-measurement"
    tasks = {
        "water": {"training_data": data},
        "other": {"training_data": {"systems": ["missing"]}},
    }
    script = tmp_path / "config" / "input.json"
    script.parent.mkdir()
    script.write_text(json.dumps({"training": {"data_dict": tasks}}))
    model = _embedding_model()
    info = compress(model, mode="required", training_script=script, task="water")
    distance = info["minimum_distance"]
    assert distance["value"] == 0.5
    assert distance["eligible_frames"] == 2609
    assert distance["group_source_frame"] == [0, 0, 2000]
    assert info["tables"][1]["grid"]["fine_bounds"] == [0, 2]
    assert "pairs.lmdb" not in json.dumps(info)


def test_virtual_sites_and_copies(tmp_path: Path) -> None:
    """The virtual Ni site is closer to O than either pair of real atoms."""
    config = deepcopy(SMALL_DPA1_CONFIG)
    config["descriptor"]["tebd_input_mode"] = "strip"
    config["type_map"] = ["Ni", "O"]
    config["spin"] = {"use_spin": [True, False], "virtual_scale": [0.3, 0.0]}
    coord = np.array([[0.1, 0, 0, 0, 0, 0], [0.5, 0, 0, 0, 0, 0]])
    arrays = {
        "coord": coord,
        "box": np.tile(np.eye(3).reshape(1, 9) * 10, (2, 1)),
        "spin": np.tile([0.0, 0, 0, 1, 0, 0], (2, 1)),
        "numb_copy": np.array([0, 3]),
    }
    path = write_system(
        tmp_path / "data", np.array([0, 1]), [arrays], type_map=["O", "Ni"]
    )
    script = tmp_path / "input.json"
    script.write_text(json.dumps({"training": {"training_data": {"systems": [path]}}}))
    model = build(config).eval()
    info = compress(model, mode="required", training_script=script)
    assert info["minimum_distance"]["eligible_frames"] == 1
    assert model.get_min_nbor_dist() == pytest.approx(0.2)


def test_missing_and_invalid_statistics(tmp_path: Path) -> None:
    """Only a known limitation permits automatic freezing without a table."""
    model = _embedding_model()
    assert compress(model, mode="off") is None
    assert compress(model, mode="auto") is None
    assert not model.get_descriptor().compress
    with pytest.raises(ValueError, match="training-script"):
        compress(model, mode="required")
    absent = tmp_path / "absent.json"
    with pytest.raises(FileNotFoundError):
        compress(model, mode="auto", training_script=absent)
    model.min_nbor_dist = float("nan")
    with pytest.raises(ValueError, match="Invalid minimum"):
        compress(model, mode="auto", training_script=absent)
    assert not model.get_descriptor().compress
    model.min_nbor_dist = 1.25
    info = compress(model, mode="auto", training_script=absent)
    assert info["minimum_distance"]["value"] == 1.25
    assert info["minimum_distance"]["source"] == "checkpoint"
    info = compress(_embedding_model(attention=1), mode="auto", training_script=absent)
    assert info["minimum_distance"] is None
    assert [entry["function"] for entry in info["tables"]] == ["type_embedding"]


def test_folded_charge_and_multiblock_response() -> None:
    """The frame constraint and both descriptor blocks use the same fixed condition."""
    config = _compressible_config("les", {"source": "charge_spin"})
    config["descriptor"].update(n_blocks=2, add_chg_spin_ebd=True)
    model = build(config).eval().requires_grad_(False)
    activate_blocks(model.get_descriptor())
    pos = torch.tensor(
        [[[0, 0, 0], [1.4, 0, 0]], [[0, 0, 0], [1.3, 0, 0]]], dtype=torch.float64
    )
    types = torch.tensor([[0, 1], [1, 0]])
    state = torch.tensor([[1, 2], [1, 2]])
    expected = forward_graph(model, pos, types, charge_spin=state)
    assert compress(model, mode="auto") is None
    assert compress(model, mode="auto", dynamic_charge_spin=True) is None
    with pytest.raises(ValueError, match="integer"):
        compress(model, mode="auto", charge_spin=[1.0000000001, 2])
    info = compress(model, mode="required", charge_spin=[1, 2])
    assert info["charge_spin"] == [1, 2]
    assert info["charge_spin_source"] == "explicit"
    actual = forward_graph(model, pos, types)
    for name in ("energy", "force", "virial"):
        torch.testing.assert_close(actual[name], expected[name], rtol=2e-5, atol=2e-6)
    with pytest.raises(ValueError, match="folded"):
        forward_graph(model, pos, types, charge_spin=torch.tensor([[1, 2], [0, 1]]))
    model.get_descriptor().compress_data.zero_()
    changed = forward_graph(model, pos, types)
    assert not torch.allclose(actual["energy"], changed["energy"])
    assert not torch.allclose(actual["force"], changed["force"])


def test_fixed_state_with_untabulated_consumer(monkeypatch: pytest.MonkeyPatch) -> None:
    """A hybrid specializes the DPA3 input even when only SE-A is tabulated."""
    config = deployment_config()
    dpa3 = config["descriptor"]
    dpa3.update(add_chg_spin_ebd=True, default_chg_spin=[0.0, 1.0])
    config["descriptor"] = {"type": "hybrid", "list": [se_e2_a_child(), dpa3]}
    model = build(config).eval().requires_grad_(False)
    model.min_nbor_dist = 0.7
    pos = torch.tensor(
        [[[0, 0, 0], [1.28, 0, 0]], [[0, 0, 0], [1.45, 0, 0]]], dtype=torch.float64
    )
    types = torch.tensor([[0, 1], [1, 0]])
    fixed = torch.tensor([[1, 2], [1, 2]])
    mixed = torch.tensor([[1, 2], [2, 3]])
    expected = forward_graph(model, pos, types, charge_spin=fixed)["energy"]
    assert not torch.allclose(
        forward_graph(model, pos, types, charge_spin=mixed)["energy"], expected
    )

    def veto() -> None:
        raise NotImplementedError("The combination requires unmodified embeddings")

    with monkeypatch.context() as patch:
        patch.setattr(model.get_descriptor(), "validate_compression", veto)
        assert compress(model, mode="auto") is None
        with pytest.raises(ValueError, match="combination"):
            compress(model, mode="required")
        assert not model.get_descriptor().descrpt_list[0].compress

    info = compress(model, mode="required", charge_spin=[1, 2])
    assert model.fixed_charge_spin == tuple(info["charge_spin"]) == (1, 2)
    for state in (None, fixed):
        actual = forward_graph(model, pos, types, charge_spin=state)
        torch.testing.assert_close(actual["energy"], expected)
    with pytest.raises(ValueError, match="folded"):
        forward_graph(model, pos, types, charge_spin=mixed)
    with pytest.raises(ValueError, match="fixed charge_spin"):
        compress(model, mode="off", dynamic_charge_spin=True)
    with pytest.raises(ValueError, match="fixed charge_spin"):
        compress(model, mode="auto", charge_spin=[0, 1])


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
