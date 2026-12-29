# SPDX-License-Identifier: LGPL-3.0-or-later
"""Read deployment programs and portable model records independently."""

import json
import os
import tempfile
import zipfile
from collections.abc import (
    Iterator,
    Mapping,
)
from contextlib import (
    contextmanager,
)
from dataclasses import (
    dataclass,
)
from pathlib import (
    Path,
)
from typing import (
    Any,
)

import torch

from deepmd.dpmodel.serialization import (
    record_to_array,
    traverse_model_dict,
)
from deepmd.pt_expt.export.aoti import (
    symbolic_shapes,
)
from deepmd.pt_expt.neighbor.canonical_graph import (
    CANONICAL_LOWER_KIND,
)

LOWER_INPUT_KINDS = frozenset({"nlist", "graph", CANONICAL_LOWER_KIND})

# PyTorch decodes extra files as UTF-8. Nested programs contain binary ZIP data.
PT2_EXTRA_PREFIX = "model/extra/"
PT2_BINARY_PREFIX = "model/data/deepmd/"


@contextmanager
def pt2_package_path(destination: str) -> Iterator[str]:
    """Publish the complete package atomically from a stable ZIP root.

    PyTorch derives the archive root from the output filename. The compiled
    program and all supplementary records must share the same root.
    """
    with tempfile.TemporaryDirectory(
        dir=os.path.dirname(os.path.abspath(destination))
    ) as directory:
        package = os.path.join(directory, "model" + Path(destination).suffix)
        yield package
        os.replace(package, destination)


def write_pt2_entries(
    package: str,
    extra_files: Mapping[str, str],
    programs: Mapping[str, Path],
) -> None:
    """Append text records and nested binary programs to the staged archive."""
    with zipfile.ZipFile(package, "a") as archive:
        for name, data in extra_files.items():
            archive.writestr(PT2_EXTRA_PREFIX + name, data)
        for name, program in programs.items():
            archive.write(program, PT2_BINARY_PREFIX + name)


@symbolic_shapes()
def place_program(
    exported: torch.export.ExportedProgram,
    device: torch.device,
    host_names: set[str] | frozenset[str],
) -> torch.export.ExportedProgram:
    """Move device inputs without specializing dynamic sizes or moving host controls.

    Moving FakeTensors checks whether their layouts are dense. As during
    tracing, these checks must not exclude singleton frames or empty halos.
    """
    from torch.export.passes import (
        move_to_device_pass,
    )

    if not host_names:
        return move_to_device_pass(exported, device)
    host_meta = {
        node.name: node.meta["val"]
        for node in exported.graph.nodes
        if node.op == "placeholder" and node.name in host_names
    }
    examples = exported.example_inputs
    moved = move_to_device_pass(exported, device)
    if host_meta:
        if examples is not None:
            args, kwargs = moved.example_inputs
            moved.example_inputs = (
                tuple(
                    old if name in host_meta else new
                    for name, old, new in zip(
                        moved.graph_signature.user_inputs,
                        examples[0],
                        args,
                        strict=True,
                    )
                ),
                kwargs,
            )
        for node in moved.graph.nodes:
            if node.name in host_meta:
                node.meta["val"] = host_meta[node.name]
        moved.validate()
    return moved


@dataclass(frozen=True)
class ArchiveRecords:
    """Deployment metadata, encoded portable weights and optional nested programs."""

    metadata: dict[str, Any]
    model_json: str | bytes
    model_def_script: dict[str, Any] | None
    checkpoint: bytes | None = None
    charge_state: bytes | None = None


def decode_model_record(model_json: str | bytes) -> dict[str, Any]:
    """Decode the portable record and restore NumPy arrays without device allocation."""
    return traverse_model_dict(json.loads(model_json), record_to_array)


def _deployment_metadata(
    metadata: dict[str, Any], model_file: str, model_json: str | bytes
) -> dict[str, Any]:
    """Resolve the model interface and validate the executable layout."""
    suffix = Path(model_file).suffix
    label = f"Invalid {suffix} file '{model_file}'"
    if not isinstance(metadata, dict):
        raise ValueError(f"{label}: metadata.json must be an object")
    kind = metadata.get("lower_input_kind")
    if not isinstance(kind, str) or kind not in LOWER_INPUT_KINDS:
        raise ValueError(
            f"{label}: expected lower_input_kind in {sorted(LOWER_INPUT_KINDS)}, got {kind!r}"
        )
    if not isinstance(metadata.get("do_atomic_virial"), bool):
        raise ValueError(
            f"{label}: expected a boolean do_atomic_virial, got {metadata.get('do_atomic_virial')!r}"
        )
    if suffix == ".pte" and (
        "output_kind" not in metadata or "full_neighbor_list" not in metadata
    ):
        from deepmd.pt_expt.export.metadata import (
            collect_common_graph_metadata,
        )
        from deepmd.pt_expt.kernels.utils import (
            kernel_target,
        )

        # A portable model can supply physical properties omitted from the
        # program metadata. The lower alone cannot establish whether a finite
        # neighbor limit preserves the model's predictions.
        if not model_json:
            raise ValueError(f"{label}: incomplete model interface requires model.json")
        cpu = torch.device("cpu")
        with cpu, kernel_target(cpu):
            model = deserialize_export_model(decode_model_record(model_json)["model"])
            metadata = collect_common_graph_metadata(model, lower_kind=kind) | metadata
    if kind == "nlist" and metadata.get("full_neighbor_list") is not False:
        raise ValueError(f"{label}: a complete neighborhood requires a graph program")
    if metadata.get("graph_main_halo") and metadata.get("has_comm_artifact"):
        raise ValueError(f"{label}: conflicting primary and separate halo programs")
    return metadata


def _pte_extra_prefix(names: set[str], model_file: str) -> str:
    """Locate the extra files written by torch.export.save."""
    # Torch through 2.7 writes an unrooted archive with a top-level version.
    if "version" in names:
        return "extra_files/"
    # The archive root derives from the original filename or the output stream.
    roots = {name.partition("/")[0] for name in names}
    if len(roots) != 1:
        raise ValueError(f"Invalid .pte file '{model_file}': expected one archive root")
    return f"{roots.pop()}/extra/"


def read_archive(model_file: str, *, for_inference: bool = False) -> ArchiveRecords:
    """Read deployment records without deserializing an executable program.

    Conversion requires portable weights. A .pte can omit deployment metadata,
    whereas the .pt2 metadata identifies its compiled lower. Inference accepts
    packages without weights and reads declared nested programs in the same pass.
    """
    suffix = Path(model_file).suffix
    with zipfile.ZipFile(model_file) as archive:
        names = set(archive.namelist())
        prefix = (
            _pte_extra_prefix(names, model_file)
            if suffix == ".pte"
            else PT2_EXTRA_PREFIX
        )

        def read(entry: str, *, required: bool = True) -> bytes:
            data = archive.read(entry) if entry in names else b""
            if required and not data:
                raise ValueError(
                    f"Invalid {suffix} file '{model_file}': missing '{entry}'"
                )
            return data

        require_metadata = for_inference or suffix == ".pt2"
        raw = read(prefix + "metadata.json", required=require_metadata)
        metadata = json.loads(raw) if raw else {}
        model = read(prefix + "model.json", required=not for_inference)
        if require_metadata:
            metadata = _deployment_metadata(metadata, model_file, model)

        script = read(prefix + "model_def_script.json", required=False)
        checkpoint = None
        charge_state = None
        if for_inference and metadata.get("canonical_checkpoint"):
            checkpoint = read(PT2_BINARY_PREFIX + "forward_lower_checkpointed.pt2")
        if for_inference and "charge_state_constants" in metadata:
            # The lower consumes folded tables, so the default condition
            # defines the input width of the separate rebuild program.
            if not metadata.get("default_chg_spin"):
                raise ValueError(
                    f"Invalid .pt2 file '{model_file}': a charge-state fold "
                    "requires default_chg_spin to define the charge-state width"
                )
            charge_state = read(PT2_BINARY_PREFIX + "charge_state.pt2")
        return ArchiveRecords(
            metadata,
            model,
            json.loads(script) if script else None,
            checkpoint,
            charge_state,
        )


def load_pte(model_file: str) -> tuple[torch.export.ExportedProgram, ArchiveRecords]:
    """Load an inference program and its deployment records with CPU storage staging."""
    extra = {"model.json": "", "model_def_script.json": "", "metadata.json": ""}
    # The caller's default device must not affect raw storage reconstruction.
    with torch.device("cpu"):
        program = torch.export.load(model_file, extra_files=extra)
    if not extra["metadata.json"]:
        raise ValueError(f"Invalid .pte file '{model_file}': missing 'metadata.json'")
    metadata = _deployment_metadata(
        json.loads(extra["metadata.json"]), model_file, extra["model.json"]
    )
    script = extra["model_def_script.json"]
    return program, ArchiveRecords(
        metadata,
        extra["model.json"],
        json.loads(script) if script else None,
    )


def deserialize_export_model(record: dict) -> torch.nn.Module:
    """Restore the PyTorch model used for deployment checks and tracing."""
    if record.get("type") == "spin_ener":
        from deepmd.pt_expt.model.spin_model import (
            SpinModel,
        )

        return SpinModel.deserialize(record)

    from deepmd.pt_expt.model.model import (
        BaseModel,
    )

    return BaseModel.deserialize(record)
