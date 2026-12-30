# SPDX-License-Identifier: LGPL-3.0-or-later
"""Single-pass compressed export through the CLI and ASE calculator."""

import logging
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch
from ase import (
    Atoms,
)

from deepmd.cli.main import (
    main,
)
from deepmd.dpmodel.serialization import (
    deserialize_model,
)
from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.bindings.records import (
    restore_neighborhood,
)
from deepmd.execution.bindings.state import (
    ModelState,
)
from deepmd.execution.programs.archive import (
    read_archive,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.export import compress as compression
from deepmd.export import (
    serialization,
    snapshot,
)
from deepmd.export.checkpoint import (
    export_checkpoint,
)
from deepmd.infer import (
    DeepPot,
)
from deepmd.integrations.ase import (
    DP,
)

from ...cases.models.water_model import (
    _config,
    _write_checkpoint,
)


@pytest.fixture(autouse=True)
def cpu_export(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(env, "DEVICE", torch.device("cpu"))
    for name in ("DP_CUDA_INFER", "DP_TRITON_INFER", "DP_COMPILE_INFER"):
        monkeypatch.delenv(name, raising=False)


def test_freeze_missing_neighbor_statistics_explains_compression_command(
    tmp_path: Path,
) -> None:
    """Models needing data statistics point to the CLI that accepts them."""
    checkpoint = _write_checkpoint(tmp_path / "model.pt", "se_e2_a")
    output = tmp_path / "model.pte"
    with pytest.raises(ValueError, match="dp compress") as error:
        main(["freeze", "-c", str(checkpoint), "-o", str(output), "--compress"])
    assert "without --compress" in str(error.value)
    assert not output.exists()


@pytest.mark.parametrize(
    ("checkpoint_bounded", "compress", "lower_kind"),
    [(True, False, "auto"), (False, True, "auto"), (False, True, "nlist")],
)
@pytest.mark.cpu_ci
def test_freeze_preserves_dpa1_neighborhood(
    tmp_path: Path, checkpoint_bounded: bool, compress: bool, lower_kind: str
) -> None:
    """Compression preserves the neighborhood selected by the checkpoint or caller."""
    config = _config("dpa1")
    config["descriptor"].update(tebd_input_mode="strip", sel=1, precision="float64")
    model = get_model(config)
    if checkpoint_bounded:
        restore_neighborhood(model, True)
    model.min_nbor_dist = 0.5
    checkpoint = tmp_path / "model.pt"
    wrapper = ModelState(model, model_params=config)
    torch.save({"model": wrapper.state_dict()}, checkpoint)
    output = str(tmp_path / "model.pte")

    args = ["freeze", "-c", str(checkpoint), "-o", output, "--lower-kind", lower_kind]
    if compress:
        args.extend(["--compress", "--single-rank"])
    main(args)
    record = serialization.serialize_from_file(output)
    bounded = checkpoint_bounded or lower_kind == "nlist"
    assert record["lower_input_kind"] == "graph"
    assert record["bounded_neighbors"] is bounded
    assert record["do_atomic_virial"] is True
    assert record["supports_embedding"] is True
    assert ("compress" in record["model"]["descriptor"]) is compress
    assert record.get("auxiliary_tables", False) is (compress and bounded)

    # Each atom has two neighbors, so the one-neighbor limit changes the energy.
    coord = np.array([[[0.0, 0.0, 0.0], [0.9, 0.0, 0.0], [-0.3, 0.8, 0.0]]])
    atype = np.array([[0, 1, 1]])
    restore_neighborhood(model, bounded)
    reference = model.eval()(
        torch.from_numpy(coord), torch.from_numpy(atype), do_atomic_virial=True
    )
    with DeepPot(output) as potential:
        results = potential.eval(coord, None, atype[0], atomic=True)
    keys = ("energy", "force", "virial", "atom_energy", "atom_virial")
    for key, value in zip(keys, results, strict=True):
        np.testing.assert_allclose(
            value, reference[key].detach().numpy(), rtol=1e-10, atol=1e-10
        )

    if compress and not bounded:
        # Shift the constant coefficient of each quintic without touching the
        # embedding network. Evaluating the network would preserve the energy.
        tables = record["model"]["descriptor"]["compress"]["@variables"]
        tables["compress_data"][0][:, ::6] += 0.25
        expected = deserialize_model(record)(coord, atype)["energy"]
        assert np.max(np.abs(expected - results[0])) > 1e-6
        changed = str(tmp_path / "perturbed.pte")
        serialization.deserialize_to_file(changed, record)
        with DeepPot(changed) as potential:
            energy = potential.eval(coord, None, atype[0])[0]
        np.testing.assert_allclose(energy, expected, rtol=1e-10, atol=1e-10)


@pytest.mark.cpu_ci
def test_freeze_compression_uses_neutral_reference(tmp_path: Path) -> None:
    """Charge-conditioned tables preserve the neutral vacuum reference."""
    config = _config("dpa4c")
    config["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[1, 2])
    config["fitting_net"]["vacuum_ref"] = True
    # The preset names the neutral ground state of both elements, which is
    # another condition than the deployment state of the model.
    config["preset_out_bias"] = {
        "energy": {
            "O": {"value": 0.0, "charge": 0, "multiplicity": 3},
            "H": {"value": 0.0, "charge": 0, "multiplicity": 2},
        }
    }
    checkpoint = _write_checkpoint(tmp_path / "model.pt", "dpa4c", config=config)
    original = checkpoint.read_bytes()
    reference = get_model(config).eval()
    ModelState(reference, model_params=config).load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=True)["model"]
    )
    fitting = reference.atomic_model.fitting_net
    original_bias = fitting.bias_atom_e.detach().numpy().copy()
    fitting.vacuum_ref = False
    with torch.no_grad():
        fitting.bias_atom_e.zero_()
        reference.atomic_model.out_bias.zero_()
    coord = torch.zeros((2, 1, 3), dtype=torch.float64)
    atype = torch.arange(2, dtype=torch.int64).reshape(2, 1)
    neutral = (
        reference.call_common(
            coord,
            atype,
            None,
            charge_spin=torch.as_tensor(
                reference.atomic_model.vacuum_charge_spin.cpu()
            ),
        )["energy"]
        .detach()
        .numpy()
        .reshape(2, 1)
    )
    deployment = (
        reference.call_common(coord, atype, None)["energy"]
        .detach()
        .numpy()
        .reshape(2, 1)
    )
    # The deployment state must differ from the reference of the preset.
    assert np.max(np.abs(deployment - neutral)) > 1e-5
    output = tmp_path / "model.pte"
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
            "--no-comm-artifact",
        ]
    )
    archive = read_archive(str(output))
    assert archive.metadata["citation_keys"] == ["Li_2026_DPA4C"]
    assert log.read_text().count("{Li_2026_DPA4C,") == 1
    assert not archive.metadata["has_comm_artifact"]
    record = archive.model_record()
    model = record["model"]
    assert "compress" in model["descriptor"]
    assert not model["fitting"]["vacuum_ref"]
    np.testing.assert_allclose(
        model["fitting"]["@variables"]["bias_atom_e"],
        original_bias - neutral,
        rtol=1e-6,
        atol=1e-7,
    )
    np.testing.assert_array_equal(
        record["@variables"]["unfolded_bias"]["0"], original_bias
    )
    assert checkpoint.read_bytes() == original

    coords = np.array([[0.0, 0.0, 0.0], [0.9, 0.0, 0.0], [-0.3, 0.8, 0.0]])
    cell = np.eye(3) * 8.0
    expected = DeepPot(str(checkpoint)).eval(coords, cell, [0, 1, 1], atomic=True)
    actual = DeepPot(str(output)).eval(coords, cell, [0, 1, 1], atomic=True)
    assert np.max(np.abs(expected[1])) > 1e-5
    for result, reference in zip(actual, expected, strict=True):
        np.testing.assert_allclose(result, reference, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"exclude_types": [[0, 1]]}, "non-empty `exclude_types`"),
        (
            {"add_chg_spin_ebd": True, "default_chg_spin": None},
            "requires `default_chg_spin`",
        ),
        ({"radial_modes": 3}, "radial_modes"),
        (
            {"n_blocks": 2, "add_chg_spin_ebd": True, "default_chg_spin": [0, 1]},
            "compact canonical",
        ),
    ],
    ids=["exclusions", "charge", "width", "blocks"],
)
def test_unsupported_compression(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    options: dict,
    error: str,
) -> None:
    """Automatic and explicit export agree on the unsupported configuration."""
    config = _config("dpa4c")
    config["descriptor"].update(options)
    model = get_model(config).eval()
    assert not compression.can_auto_compress(model)
    assert "Freezing without compression" in caplog.text
    assert error in caplog.text
    output = tmp_path / "explicit.pt2"
    with pytest.raises(ValueError, match=error):
        compression.compress_model(model, str(output))
    assert not output.exists()


def test_cuda_compression_rejects_excluded_pairs(nvidia_target: torch.device) -> None:
    """A multi-block NVIDIA export requires an unfiltered canonical graph."""
    config = _config("dpa4c")
    config["descriptor"]["n_blocks"] = 2
    config["pair_exclude_types"] = [[0, 1]]
    reason = snapshot.compressed_export_unsupported_reason(
        get_model(config).eval(), device=nvidia_target
    )
    assert reason is not None and "pair_exclude_types" in reason


def test_compression_respects_required_vectors(monkeypatch: pytest.MonkeyPatch) -> None:
    """A bridged model checks vector availability before compression and on reload."""
    config = _config("dpa4c")
    config.update(bridging_method="ZBL", long_range={"type": "latent_charge"})
    scalar = get_model(config).eval()
    assert compression.can_auto_compress(scalar)
    scalar.enable_compression()
    record = {"model": scalar.serialize()}

    model = get_model(config).eval()
    learned, _ = model.atomic_model.fused_decomposition()
    monkeypatch.setattr(type(learned.long_range), "requires_l1", lambda self: True)
    assert not compression.can_auto_compress(model)
    with pytest.raises(NotImplementedError, match="degree-one"):
        model.enable_compression()
    assert not learned.descriptor.compress
    with pytest.raises(NotImplementedError, match="degree-one"):
        snapshot.resolve_export("model.pt2", record, "auto")


@pytest.mark.cpu_ci
def test_ase_float64_fallback_exports_and_evaluates(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    config = _config("dpa4c")
    config["descriptor"]["precision"] = "float64"
    config["fitting_net"]["precision"] = "float64"
    checkpoint = _write_checkpoint(tmp_path / "model.pt", "dpa4c", config=config)
    output = tmp_path / "explicit.pt2"
    with pytest.raises(ValueError, match="requires descriptor precision"):
        export_checkpoint(str(checkpoint), str(output), compress=True)
    assert not output.exists()
    atoms = Atoms(
        "OH2",
        positions=[[0.0, 0.0, 0.0], [0.9, 0.0, 0.0], [-0.3, 0.8, 0.0]],
        cell=[8.0, 8.0, 8.0],
        pbc=True,
        calculator=DP(checkpoint),
    )
    expected = atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress()
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="deepmd.integrations.ase"):
        atoms.calc = DP(checkpoint, freeze=True)
    actual = atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress()
    assert "Freezing without compression" in caplog.text
    assert "requires descriptor precision" in caplog.text
    snapshot = serialization.serialize_from_file(str(tmp_path / "model-ase_single.pt2"))
    assert "compress" not in snapshot["model"]["descriptor"]
    for reference, result in zip(expected, actual, strict=True):
        np.testing.assert_allclose(result, reference, rtol=1e-6, atol=1e-8)
