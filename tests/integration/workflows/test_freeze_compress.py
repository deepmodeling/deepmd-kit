# SPDX-License-Identifier: LGPL-3.0-or-later
"""Freeze selected neighborhoods and electronic states through the public API."""

from copy import (
    deepcopy,
)
from dataclasses import (
    replace,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest

from deepmd import (
    infer,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.cli.main import (
    main,
)
from deepmd.deploy.package import (
    inspect,
)
from deepmd.dpmodel import (
    build,
)
from tests.cases.model_inputs.dpa4c import (
    water_model,
)
from tests.cases.model_inputs.water import (
    _config,
)
from tests.support.checkpoint.writing import (
    _save_pt_checkpoint,
    _write_checkpoint,
)

pytestmark = pytest.mark.cpu_ci
OUTPUTS = ("energy", "force", "virial", "atom_energy", "atom_virial")


def _water() -> AtomicFrames:
    """The oxygen has two hydrogen neighbors within the short-range cutoff."""
    return AtomicFrames(
        np.array([[0.0, 0.0, 0.0], [0.9, 0.0, 0.0], [-0.3, 0.8, 0.0]]),
        np.array([0, 1, 1]),
        type_map=("O", "H"),
    )


@pytest.mark.parametrize(
    ("bounded", "compress"),
    [(True, False), (True, True), (False, True)],
    ids=["bounded", "compressed-bounded", "compressed-full"],
)
def test_freeze_preserves_dpa1_neighborhood(
    tmp_path: Path, bounded: bool, compress: bool
) -> None:
    """A recorded one-slot limit changes the energy relative to a full graph."""
    config = _config("dpa1")
    config["descriptor"].update(tebd_input_mode="strip", sel=1, precision="float64")
    model = build(config).eval()
    model.min_nbor_dist = 0.5
    frames = _water()
    contrast = deepcopy(model)
    contrast.restore_neighborhood(not bounded)
    with infer.open_session(contrast, device="cpu") as alternative:
        other = alternative.predict(frames, outputs=("energy",))

    model.restore_neighborhood(bounded)
    checkpoint = tmp_path / "model.pt"
    _save_pt_checkpoint(model, config, checkpoint)
    with infer.open_session(model, device="cpu") as source:
        expected = source.predict(frames, outputs=OUTPUTS)
    assert abs(other["energy"][0] - expected["energy"][0]) > 1e-6

    path = tmp_path / "frozen.pt2"
    args = ["freeze", "-c", str(checkpoint), "-o", str(path)]
    if compress:
        args.append("--compress")
    main(args)
    info = inspect(path)
    if compress:
        assert info.compression is not None
        assert "radial_embedding" in {
            table["function"] for table in info.compression["tables"]
        }
    else:
        assert info.compression is None
    with infer.open_session(path, device="cpu") as frozen:
        actual = frozen.predict(frames, outputs=OUTPUTS)
    for name in OUTPUTS:
        np.testing.assert_allclose(
            actual[name],
            expected[name],
            rtol=1e-10,
            atol=1e-10,
            equal_nan=False,
            err_msg=name,
        )


def test_freeze_compression_uses_neutral_reference(tmp_path: Path) -> None:
    """Fold each element's isolated reference before fixing the deployment state."""
    config = water_model()
    config["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[1, 2])
    config["fitting_net"]["vacuum_ref"] = True
    config["preset_out_bias"] = {
        "energy": {
            "O": {"value": 0.0, "charge": 0, "multiplicity": 3},
            "H": {"value": 0.0, "charge": 0, "multiplicity": 2},
        }
    }
    checkpoint = _write_checkpoint(tmp_path / "model.pt", config)
    original = checkpoint.read_bytes()
    atoms = AtomicFrames(np.zeros((2, 1, 3)), np.array([[0], [1]]), type_map=("O", "H"))
    neutral = replace(atoms, conditions={"charge_spin": np.array([[0, 3], [0, 2]])})
    water = replace(_water(), pbc=True, cell=np.eye(3) * 8.0)
    with infer.open_session(checkpoint, device="cpu") as source:
        reference = source.predict(neutral, outputs=("energy",))
        charged = source.predict(atoms, outputs=("energy",))
        expected = source.predict(water, outputs=OUTPUTS)
    np.testing.assert_allclose(reference["energy"], 0.0, atol=1e-6)
    assert np.max(np.abs(charged["energy"])) > 1e-5
    assert np.max(np.abs(expected["force"])) > 1e-5

    output = tmp_path / "model.pt2"
    log = tmp_path / "freeze.log"
    main(
        [
            "freeze",
            "-c",
            str(checkpoint),
            "-o",
            str(output),
            "--log-path",
            str(log),
            "--compress",
        ]
    )
    info = inspect(output)
    assert info.citations == ("Li_2026_DPA4C",)
    assert log.read_text().count("{Li_2026_DPA4C,") == 1
    assert info.compression["charge_spin"] == (1, 2)
    assert checkpoint.read_bytes() == original

    with infer.open_session(output, device="cpu") as frozen:
        result = frozen.predict(atoms, outputs=("energy",))
        explicit = replace(
            atoms, conditions={"charge_spin": np.array([[1, 2], [1, 2]])}
        )
        same = frozen.predict(explicit, outputs=("energy",))
        np.testing.assert_allclose(result["energy"], same["energy"], atol=1e-10)
        late = replace(atoms, conditions={"charge_spin": np.array([[1, 2], [0, 2]])})
        for conflict in (neutral, late):
            with pytest.raises(ValueError, match="charge_spin"):
                frozen.predict(conflict, outputs=("energy",))
        actual = frozen.predict(water, outputs=OUTPUTS)
    np.testing.assert_allclose(result["energy"], charged["energy"], atol=1e-6)
    for name in OUTPUTS:
        np.testing.assert_allclose(
            actual[name],
            expected[name],
            rtol=1e-5,
            atol=1e-6,
            equal_nan=False,
            err_msg=name,
        )
