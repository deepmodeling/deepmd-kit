# SPDX-License-Identifier: LGPL-3.0-or-later
"""Folding isolated references preserves live conditions and the caller's state."""

import copy
from pathlib import (
    Path,
)

import pytest
import torch

from deepmd import (
    deploy,
    execution,
)
from deepmd.deploy.freezer import (
    Artifact,
)
from deepmd.deploy.package import (
    inspect,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.execution.programs.graph import (
    forward_graph,
)
from deepmd.structures import (
    AtomicFrames,
)

from ...cases.models.dpa1 import (
    SMALL_DPA1_CONFIG,
)
from ...cases.models.dpa4c import (
    _compressed_config,
    _config,
)
from ...cases.models.vacuum_reference import (
    PRESET,
)
from ..support.dpa4c_graph import (
    activate_charge_projection,
)
from .frames import (
    ENERGY,
    assert_frame_outputs,
    freeze_frames,
)

pytestmark = pytest.mark.cpu_ci


@pytest.mark.parametrize("compress", [False, True])
def test_dpa4c_site_responses(tmp_path: Path, compress: bool) -> None:
    """Test the full-precision model and the FP32 table without optional terms."""
    model = build(_compressed_config() if compress else _config()).cpu().eval()
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.1, 0.2, 0.3], [0.1, 1.3, 0.2]]],
        dtype=torch.float64,
    )
    types = torch.tensor([[0, 1, 0]])
    expected = forward_graph(model, coord, types, do_atomic_virial=True)
    model.train()
    state = torch.random.get_rng_state()
    frozen = freeze_frames(
        model, tmp_path / "sites.pt2", compression="required" if compress else "off"
    )
    assert model.training and not model.get_descriptor().compress
    torch.testing.assert_close(torch.random.get_rng_state(), state)
    assert (frozen.package.info.compression is not None) is compress
    assert "charge_spin" not in frozen.package.info.input_specs
    result = frozen(AtomicFrames(coord, types))
    assert all(expected[key].abs().max() > 1e-6 for key in result)
    if compress:
        assert_frame_outputs(result, expected, rtol=1e-4, atol=8e-6)
    else:
        assert_frame_outputs(result, expected)


def test_dynamic_charge_spin(tmp_path: Path) -> None:
    """Explicit conditions apply per frame even after evaluating the default state."""
    config = _compressed_config()
    config["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[2, 3])
    model = build(config).cpu().eval()
    activate_charge_projection(model)
    frozen = freeze_frames(model, tmp_path / "charged.pt2")
    assert frozen.package.info.default_values["charge_spin"] == (2, 3)
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.1, 0.2, 0.3], [0.1, 1.3, 0.2]]],
        dtype=torch.float64,
    ).repeat(2, 1, 1)
    types = torch.tensor([[0, 1, 0], [0, 1, 0]])
    default = frozen(AtomicFrames(coord, types))
    states = torch.tensor([[0, 1], [2, 3]], dtype=torch.int64)
    for charge in (states, states.flip(0), states):
        expected = forward_graph(
            model, coord, types, charge_spin=charge, do_atomic_virial=True
        )
        result = frozen(AtomicFrames(coord, types, conditions={"charge_spin": charge}))
        assert_frame_outputs(result, expected, rtol=1e-4, atol=8e-6)
        charged = charge[:, 0] == 2
        torch.testing.assert_close(
            result["energy"][charged], default["energy"][charged]
        )
        assert not torch.equal(result["energy"][0], result["energy"][1])


def test_rejected_reference_fold(tmp_path: Path) -> None:
    """Acceptance observes a verified fold. Rejection leaves weights and files intact."""
    config = copy.deepcopy(SMALL_DPA1_CONFIG)
    config["fitting_net"]["vacuum_ref"] = True
    config["preset_out_bias"] = PRESET
    model = build(config).cpu().eval()
    model.restore_neighborhood(True)
    atomic = model.atomic_model
    descriptor = atomic.descriptor
    with torch.no_grad():
        zero_mean = atomic.vacuum_descriptor()
        descriptor.se_atten.mean.fill_(0.3)
        assert not torch.allclose(atomic.vacuum_descriptor(), zero_mean)
    types = torch.tensor([[0], [1]])
    xyz = torch.zeros(2, 1, 3, dtype=torch.float64)
    expected = forward_graph(model, xyz, types)
    target = execution.Target(torch.device("cpu"))
    request = execution.Request(ENERGY[:3])
    path = tmp_path / "published.pt2"
    prior = b"previous generation"
    path.write_bytes(prior)
    model.train()

    def reject(artifact: Artifact) -> None:
        assert artifact.path != path
        assert inspect(artifact.path).bounded_neighbors
        evaluate = deploy.load(artifact.path, request=request, target=target)
        assert_frame_outputs(evaluate(AtomicFrames(xyz, types)), expected)
        raise RuntimeError("host refused the staged model")

    with pytest.raises(RuntimeError, match="host refused"):
        deploy.freeze(model, path, entries=((request, target),), accept=reject)
    assert model.training and atomic.descriptor is descriptor
    assert atomic.fitting_net.needs_vacuum_descriptor()
    assert path.read_bytes() == prior and list(tmp_path.iterdir()) == [path]
    torch.testing.assert_close(forward_graph(model.eval(), xyz, types), expected)


def test_compiler_error_preserves_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Failed code generation cannot select a different program or publish partial data."""
    from unittest import (
        mock,
    )

    config = _compressed_config()
    config["fitting_net"].update(vacuum_ref=True, dim_case_embd=3)
    config["type_map"] = ["O", "H"]
    config["preset_out_bias"] = PRESET
    model = build(config).cpu().train()
    model.get_fitting_net().set_case_embd(1)
    inputs = copy.deepcopy(model.state_dict())
    failure = RuntimeError("compiler failed")
    compiler = mock.Mock(side_effect=failure)
    monkeypatch.setattr(torch._inductor, "aoti_compile_and_package", compiler)
    path = tmp_path / "failed.pt2"
    with pytest.raises(RuntimeError, match="compiler failed") as caught:
        freeze_frames(model, path, ENERGY[:3], compression="auto")
    assert caught.value is failure
    compiler.assert_called_once()
    assert not path.exists()
    assert model.training and model.get_fitting_net().dim_case_embd == 3
    assert not model.get_descriptor().compress
    torch.testing.assert_close(model.state_dict(), inputs)
