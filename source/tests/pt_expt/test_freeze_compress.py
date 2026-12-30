# SPDX-License-Identifier: LGPL-3.0-or-later
"""Single-pass compressed export through the CLI and ASE calculator."""

import json
import logging
import zipfile
from pathlib import (
    Path,
)
from unittest import (
    mock,
)

import numpy as np
import pytest
import torch
from ase import (
    Atoms,
)

from deepmd.calculator import (
    DP,
)
from deepmd.infer import (
    DeepPot,
)
from deepmd.main import (
    parse_args,
)
from deepmd.pt_expt.entrypoints import main as entrypoints
from deepmd.pt_expt.export import compress as compression
from deepmd.pt_expt.export import (
    serialization,
    snapshot,
)
from deepmd.pt_expt.model.get_model import (
    get_model,
)
from deepmd.pt_expt.model.graph_lower import (
    CanonicalRoute,
    resolve_canonical_lower,
)
from deepmd.pt_expt.model.state import (
    ModelState,
)
from deepmd.pt_expt.runtime import (
    env,
)

from .test_calculator import (
    _config,
    _write_checkpoint,
)


@pytest.fixture(autouse=True)
def cpu_export(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(env, "DEVICE", torch.device("cpu"))
    for name in ("DP_CUDA_INFER", "DP_TRITON_INFER", "DP_COMPILE_INFER"):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize("no_comm", [None, "--single-rank", "--no-comm-artifact"])
@pytest.mark.parametrize("compress", [False, True])
def test_freeze_cli_compression_option(
    tmp_path: Path, compress: bool, no_comm: str | None
) -> None:
    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()
    args = ["--pt-expt", "freeze", "-c", str(checkpoint)]
    if compress:
        args.append("--compress")
    if no_comm:
        args.append(no_comm)
    flags = parse_args(args)
    with (
        mock.patch("deepmd.loggers.loggers.set_log_handles"),
        mock.patch.object(entrypoints, "freeze") as freeze,
    ):
        entrypoints.main(flags)
    assert freeze.call_args.kwargs["compress"] is compress
    assert freeze.call_args.kwargs["with_comm"] is (no_comm is None)
    assert freeze.call_args.kwargs["fitting_precision"] == "auto"


@pytest.mark.parametrize("command", ["freeze", "compress"])
@pytest.mark.parametrize("mode", ["auto", "fp32", "fp16x6", "fp16x3"])
def test_cli_fitting_precision(tmp_path: Path, command: str, mode: str) -> None:
    args = ["--pt-expt", command, "--fitting-precision", mode, "-o", "model.pt2"]
    if command == "freeze":
        checkpoint = tmp_path / "model.pt"
        checkpoint.touch()
        args.extend(["-c", str(checkpoint), "--compress"])
    with (
        mock.patch("deepmd.loggers.loggers.set_log_handles"),
        mock.patch.object(entrypoints, "freeze") as freeze,
        mock.patch(
            "deepmd.pt_expt.entrypoints.compress.enable_compression"
        ) as compress,
    ):
        entrypoints.main(parse_args(args))
    call = freeze if command == "freeze" else compress
    assert call.call_args.kwargs["fitting_precision"] == mode


@pytest.mark.parametrize("command", ["freeze", "compress"])
def test_cli_rejects_invalid_fitting_precision(command: str) -> None:
    with pytest.raises(SystemExit):
        parse_args(["--pt-expt", command, "--fitting-precision", "fp16"])
    with pytest.raises(SystemExit):
        parse_args(["--pt", command, "--fitting-precision", "fp16x6"])


@pytest.mark.parametrize("mode", ["fp32", "fp16x3", "fp16x6"])
@pytest.mark.parametrize(
    ("kind", "compress"), [("dpa4c", True), ("dpa4c", False), ("dense", False)]
)
def test_explicit_fitting_precision_requires_cuda_dpa4c(
    tmp_path: Path, kind: str, compress: bool, mode: str
) -> None:
    checkpoint = _write_checkpoint(tmp_path / "model.pt", kind)
    with pytest.raises(ValueError, match=rf"{mode} requires .*CUDA DPA4C"):
        entrypoints.freeze(
            str(checkpoint),
            str(tmp_path / "model.pt2"),
            compress=compress,
            with_comm=False,
            fitting_precision=mode,
        )


@pytest.mark.parametrize("backend", ["pt", "tf", "pd", "jax"])
@pytest.mark.parametrize(
    "option", ["--compress", "--single-rank", "--no-comm-artifact"]
)
def test_freeze_cli_rejects_unsupported_compression(
    backend: str, option: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """Unsupported backends reject compression instead of ignoring the flag."""
    with pytest.raises(SystemExit) as error:
        parse_args([f"--{backend}", "freeze", option])
    assert error.value.code == 2
    message = capsys.readouterr().err
    assert option in message and "requires --pt-expt" in message


def test_freeze_missing_neighbor_statistics_explains_compression_command(
    tmp_path: Path,
) -> None:
    """Models needing data statistics point to the CLI that accepts them."""
    checkpoint = _write_checkpoint(tmp_path / "model.pt", "dense")
    output = tmp_path / "model.pte"
    with pytest.raises(ValueError, match="dp --pt-expt compress") as error:
        entrypoints.freeze(str(checkpoint), str(output), compress=True)
    assert "without --compress" in str(error.value)
    assert not output.exists()


@pytest.mark.parametrize(
    ("disabled", "compress", "lower_kind"),
    [(True, False, "auto"), (False, True, "auto"), (False, True, "nlist")],
)
@pytest.mark.cpu_ci
def test_freeze_preserves_dpa1_neighborhood(
    tmp_path: Path, disabled: bool, compress: bool, lower_kind: str
) -> None:
    """Compression preserves the neighborhood selected by the checkpoint or caller."""
    config = _config("dpa1")
    config["descriptor"].update(tebd_input_mode="strip", sel=1, precision="float64")
    model = get_model(config)
    if disabled:
        model.atomic_model.descriptor.disable_graph_lower()
    model.min_nbor_dist = 0.5
    checkpoint = tmp_path / "model.pt"
    wrapper = ModelState(model, model_params=config)
    torch.save({"model": wrapper.state_dict()}, checkpoint)
    output = str(tmp_path / "model.pt2")

    with mock.patch("deepmd.pt_expt.export.package.compile_programs", return_value={}):
        entrypoints.freeze(
            str(checkpoint), output, compress=compress, lower_kind=lower_kind
        )
    record = serialization.serialize_from_file(output)
    bounded = disabled or lower_kind == "nlist"
    assert record["lower_input_kind"] == ("nlist" if bounded else "graph")
    assert record["bounded_neighbors"] is bounded
    assert ("compress" in record["model"]["descriptor"]) is compress
    assert record.get("auxiliary_tables", False) is compress


@pytest.mark.parametrize("compress", [False, True])
@pytest.mark.cpu_ci
def test_freeze_compression_changes_snapshot_before_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, compress: bool
) -> None:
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
    enable_compression = type(reference).enable_compression

    def check_reference_before_compression(
        model: torch.nn.Module, *args: object, **kwargs: object
    ) -> None:
        np.testing.assert_allclose(
            model.atomic_model.fitting_net.bias_atom_e.detach().numpy(),
            original_bias - neutral,
            rtol=1e-6,
            atol=1e-7,
        )
        enable_compression(model, *args, **kwargs)

    monkeypatch.setattr(
        type(reference), "enable_compression", check_reference_before_compression
    )
    captured = {}

    def capture(model_file: str, data: dict, **kwargs: object) -> list[str]:
        captured.update(data=data, options=kwargs)
        return []

    monkeypatch.setattr(serialization, "deserialize_to_file", capture)
    monkeypatch.setattr(compression, "deserialize_to_file", capture)
    entrypoints.freeze(
        str(checkpoint),
        str(tmp_path / "model.pt2"),
        compress=compress,
        with_comm=False,
        fitting_precision="fp32",
    )
    model = captured["data"]["model"]
    assert ("compress" in model["descriptor"]) is compress
    assert model["fitting"]["vacuum_ref"] is (not compress)
    np.testing.assert_allclose(
        model["fitting"]["@variables"]["bias_atom_e"],
        original_bias - neutral if compress else original_bias,
        rtol=1e-6,
        atol=1e-7,
    )
    assert captured["options"]["with_comm"] is False
    assert captured["options"]["fitting_precision"] == "fp32"
    # a .pt2 archive of a graph model selects its lower schema at export
    assert captured["options"]["lower_kind"] == "auto"
    assert checkpoint.read_bytes() == original


@pytest.mark.parametrize(
    "case",
    ["precision", "exclusions", "charge_state", "widths", "blocks", "folded_stack"],
)
def test_ase_falls_back_but_explicit_compression_reports_ineligibility(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    config = _config("dpa4c")
    if case == "precision":
        config["descriptor"]["precision"] = "float64"
        config["fitting_net"]["precision"] = "float64"
        error = "requires descriptor precision"
    elif case == "exclusions":
        config["descriptor"]["exclude_types"] = [[0, 1]]
        error = "non-empty `exclude_types`"
    elif case == "widths":
        config["descriptor"]["radial_modes"] = 3
        error = "radial_modes"
    elif case == "folded_stack":
        config["descriptor"].update(
            n_blocks=2, add_chg_spin_ebd=True, default_chg_spin=[0, 1]
        )
        error = "compact canonical"
    elif case == "blocks":
        # On a CUDA target, the compact canonical operators alone evaluate a
        # compressed model of several blocks, and they exclude no type pair.
        def cuda_route(
            model: torch.nn.Module,
            *,
            device: torch.device | None = None,
            as_compressed: bool = False,
        ) -> CanonicalRoute:
            return resolve_canonical_lower(
                model, device=torch.device("cuda"), as_compressed=as_compressed
            )

        monkeypatch.setattr(snapshot, "resolve_canonical_lower", cuda_route)
        config["descriptor"]["n_blocks"] = 2
        config["pair_exclude_types"] = [[0, 1]]
        error = "pair_exclude_types"
    else:
        config["descriptor"]["add_chg_spin_ebd"] = True
        config["descriptor"]["default_chg_spin"] = None
        error = "requires `default_chg_spin`"
    checkpoint = _write_checkpoint(tmp_path / "model.pt", "dpa4c", config=config)
    loaded = DeepPot(str(checkpoint))

    def write_artifact(output: str, data: dict, **kwargs: object) -> list[str]:
        Path(output).write_bytes(b"export")
        return []

    with (
        mock.patch("deepmd.calculator.DeepPot", return_value=loaded),
        mock.patch.object(
            serialization, "deserialize_to_file", side_effect=write_artifact
        ) as freeze,
        caplog.at_level(logging.WARNING, logger="deepmd.calculator"),
    ):
        DP(checkpoint, freeze=True)
    assert "compress" not in freeze.call_args.args[1]["model"]["descriptor"]
    assert "Freezing without compression" in caplog.text
    assert error in caplog.text
    output = tmp_path / "explicit.pt2"
    with pytest.raises(ValueError, match=error):
        entrypoints.freeze(str(checkpoint), str(output), compress=True)
    assert not output.exists()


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
def test_compressed_freeze_compiles_one_cpu_artifact(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    checkpoint = _write_checkpoint(tmp_path / "model.pt", "dpa4c")
    output = tmp_path / "model.pt2"

    def compile_package(
        exported: torch.export.ExportedProgram, package_path: str, **kwargs: object
    ) -> None:
        with zipfile.ZipFile(package_path, "w") as archive:
            archive.writestr("model/data.pkl", b"")

    caplog.set_level(logging.INFO, logger="deepmd.utils.bibliography")
    with mock.patch(
        "torch._inductor.aoti_compile_and_package", side_effect=compile_package
    ) as compile_mock:
        entrypoints.freeze(str(checkpoint), str(output), compress=True, with_comm=False)
    assert compile_mock.call_count == 1
    with zipfile.ZipFile(output) as archive:
        metadata = json.loads(archive.read("model/extra/metadata.json"))
        assert metadata["has_comm_artifact"] is False
        assert metadata["lower_input_kind"] == "graph"
        assert metadata["citation_keys"] == ["Li_2026_DPA4C"]
        assert caplog.text.count("{Li_2026_DPA4C,") == 1
        assert "model/data/deepmd/forward_lower_with_comm.pt2" not in archive.namelist()
    snapshot = serialization.serialize_from_file(str(output))
    assert "compress" in snapshot["model"]["descriptor"]


@pytest.mark.cpu_ci
def test_ase_float64_fallback_exports_and_evaluates(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    config = _config("dpa4c")
    config["descriptor"]["precision"] = "float64"
    config["fitting_net"]["precision"] = "float64"
    checkpoint = _write_checkpoint(tmp_path / "model.pt", "dpa4c", config=config)
    atoms = Atoms(
        "OH2",
        positions=[[0.0, 0.0, 0.0], [0.9, 0.0, 0.0], [-0.3, 0.8, 0.0]],
        cell=[8.0, 8.0, 8.0],
        pbc=True,
        calculator=DP(checkpoint),
    )
    expected = atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress()
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="deepmd.calculator"):
        atoms.calc = DP(checkpoint, freeze=True)
    actual = atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress()
    assert "Freezing without compression" in caplog.text
    snapshot = serialization.serialize_from_file(str(tmp_path / "model-ase_single.pt2"))
    assert "compress" not in snapshot["model"]["descriptor"]
    for reference, result in zip(expected, actual, strict=True):
        np.testing.assert_allclose(result, reference, rtol=1e-6, atol=1e-8)
