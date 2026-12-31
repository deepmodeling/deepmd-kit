# SPDX-License-Identifier: LGPL-3.0-or-later
"""Communication package transactions and artifact contents."""

import contextlib
import dataclasses
import json
import zipfile
from pathlib import (
    Path,
)
from unittest import (
    mock,
)

import pytest
import torch

from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.programs.contract import (
    CUDAFreezeProfile,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.export import (
    package,
    serialization,
    snapshot,
    tracing,
)


@pytest.mark.parametrize(
    "mode", ["local", "distributed", "failed_comm", "device", "outputs", "axis"]
)
def test_communication_artifact_is_optional(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    mode: str,
) -> None:
    """A destination changes only once all requested programs are packaged."""
    from ...cases.models.dpa4 import (
        dpa4_model_config,
    )

    monkeypatch.setattr(env, "DEVICE", torch.device("cpu"))
    monkeypatch.setattr(
        "deepmd.execution.programs.metadata.supports_exchange",
        lambda device, *, compact: device.type == "cpu" and not compact,
    )
    data = {"model": get_model(dpa4_model_config()).serialize()}
    prepare = snapshot.prepare_model

    def prepare_with_profile(
        export: snapshot.ExportSnapshot, *, do_atomic_virial: bool, with_comm: bool
    ) -> snapshot.PreparedModel:
        prepared = prepare(
            export, do_atomic_virial=do_atomic_virial, with_comm=with_comm
        )
        return dataclasses.replace(
            prepared, cuda_profile=CUDAFreezeProfile(sample_atoms=19)
        )

    def trace(
        prepared: snapshot.PreparedModel, *, with_comm: bool = False
    ) -> tracing.TracedLower:
        program = mock.sentinel.communication if with_comm else mock.sentinel.main
        frames = 1 if with_comm else "s14"
        nodes = "s30" if with_comm else "s31"
        metadata = {
            **prepared.metadata,
            "output_keys": ["energy"],
            "program_layout": {
                "device": "cpu",
                "inputs": [
                    {
                        "name": name,
                        "tensor": {"device": "cpu", "dtype": "int64", "shape": [size]},
                    }
                    for name, size in (("atype", nodes), ("n_node", frames))
                ],
                "outputs": [
                    {
                        "device": "cpu",
                        "dtype": "float32"
                        if with_comm and mode == "outputs"
                        else "float64",
                        "shape": [nodes if with_comm and mode == "axis" else frames, 1],
                    }
                ],
            },
        }
        return tracing.TracedLower(program, metadata)

    def compile_package(exported: object, package_path: str, **kwargs: object) -> None:
        if exported is mock.sentinel.communication and mode == "failed_comm":
            raise RuntimeError("communication compilation failed")
        with zipfile.ZipFile(package_path, "w") as archive:
            archive.writestr("model/data.pkl", b"")

    monkeypatch.setattr(snapshot, "prepare_model", prepare_with_profile)
    monkeypatch.setattr(package, "trace_lower", trace)
    output = tmp_path / "model.pt2"
    original = b"existing model"
    output.write_bytes(original)
    single_process = mode == "local"
    kwargs = {"with_comm": False} if single_process else {}
    caplog.set_level("INFO", logger=serialization.__name__)
    compiler = mock.Mock(side_effect=compile_package)
    monkeypatch.setattr("torch._inductor.aoti_compile_and_package", compiler)
    monkeypatch.setattr(
        torch._C._aoti.AOTIModelPackageLoader,
        "load_metadata_from_package",
        lambda path, name: {"AOTI_DEVICE_KEY": "cuda" if mode == "device" else "cpu"},
    )
    errors = {
        "failed_comm": "communication compilation failed",
        "device": "graph targets cpu",
        "outputs": "output schema",
        "axis": "output schema",
    }
    outcome = (
        pytest.raises(RuntimeError, match=errors[mode])
        if mode in errors
        else contextlib.nullcontext()
    )
    training = {"optimizer": object(), "ema": object()}
    data["training"] = training
    with outcome:
        serialization.deserialize_to_file(
            str(output),
            data,
            lower_kind="graph",
            **kwargs,
        )
    assert data["training"] is training
    descriptor = data["model"]["descriptor"]["type"]
    assert any(
        str(output) in message and f"descriptors {descriptor}" in message
        for message in caplog.messages
    )
    programs = [mock.sentinel.main]
    if mode in ("failed_comm", "distributed"):
        programs.append(mock.sentinel.communication)
    assert [call.args[0] for call in compiler.call_args_list] == programs
    for call in compiler.call_args_list:
        options = call.kwargs["inductor_configs"]
        assert options["realize_opcount_threshold"] == 0
        assert not options.get("max_autotune_gemm")
    if mode in errors:
        assert output.read_bytes() == original
        assert list(tmp_path.iterdir()) == [output]
        return
    with zipfile.ZipFile(output) as archive:
        record = json.loads(archive.read("model/extra/model.json"))
        assert record.keys() == {"model"}
        assert record["model"]["descriptor"]["type"] == descriptor
        metadata = json.loads(archive.read("model/extra/metadata.json"))
        assert metadata["freeze_profile"] == [19, 0]
        assert not metadata["autotune_gemm"]
        assert metadata["has_comm_artifact"] is (not single_process)
        assert (
            "model/data/deepmd/forward_lower_with_comm.pt2" in archive.namelist()
        ) is (not single_process)
