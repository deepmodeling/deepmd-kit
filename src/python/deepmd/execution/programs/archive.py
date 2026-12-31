# SPDX-License-Identifier: LGPL-3.0-or-later
"""Read and write deployment records and load portable inference programs."""

from __future__ import (
    annotations,
)

import copy
import json
import math
import os
import shutil
import sys
import tempfile
import zipfile
from collections.abc import (
    Mapping,
)
from contextlib import (
    contextmanager,
    nullcontext,
)
from dataclasses import (
    dataclass,
)
from functools import (
    cache,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.dpmodel.neighbor.graph import (
    PME_MESH,
)
from deepmd.dpmodel.output_def import (
    FittingOutputDef,
    ModelOutputDef,
    OutputVariableDef,
)
from deepmd.dpmodel.serialization import (
    CANONICAL_LOWER_KIND,
    model_to_array_records,
    read_saved_min_nbor_dist,
    record_to_array,
    traverse_model_dict,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )
    from contextlib import (
        AbstractContextManager,
    )

    import torch
    from torch._inductor.package import (
        AOTICompiledModel,
    )

LOWER_INPUT_KINDS = frozenset({"graph", CANONICAL_LOWER_KIND})
COMPACT_INDEX_LAYOUT = {
    "canonical_index_dtype": "auto",
    "canonical_index_storage": "byte_words",
}

# PyTorch decodes extra files as UTF-8. Nested programs contain binary ZIP data.
PT2_EXTRA_PREFIX = "model/extra/"
PT2_BINARY_PREFIX = "model/data/deepmd/"
CHECKPOINT_PROGRAM = "forward_lower_checkpointed.pt2"
COMM_PROGRAM = "forward_lower_with_comm.pt2"
CHARGE_STATE_PROGRAM = "charge_state.pt2"


def archive_extra_files(data: dict, metadata: dict) -> tuple[dict[str, str], list[str]]:
    """Encode the portable snapshot and return the method keys stored alongside it."""
    from deepmd.citation import (
        model_citation_keys,
    )

    # Runtime programs, construction parameters and weights have independent
    # entries. Only model variables and the measured distance belong in model.json.
    snapshot = {"model": data["model"]}
    minimum = read_saved_min_nbor_dist(None, data)
    if minimum is not None:
        snapshot["min_nbor_dist"] = minimum
    if (biases := (data.get("@variables") or {}).get("unfolded_bias")) is not None:
        snapshot["@variables"] = {"unfolded_bias": biases}
    # Feature evaluation must use the same embedding as the traced program
    # when the archive stores tables solely for conversion.
    if data.get("auxiliary_tables"):
        metadata = {**metadata, "auxiliary_tables": True}
    keys = model_citation_keys(snapshot["model"])
    files = {
        "metadata.json": json.dumps({**metadata, "citation_keys": keys}),
        "model_def_script.json": json.dumps(data.get("model_def_script") or {}),
        "model.json": json.dumps(
            model_to_array_records(snapshot), separators=(",", ":")
        ),
    }
    return files, keys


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


@dataclass(frozen=True)
class ArchiveRecords:
    """Deployment metadata, encoded portable weights and optional nested programs."""

    metadata: dict[str, Any]
    model_json: str | bytes
    model_def_script: dict[str, Any] | None
    checkpoint: bytes | None = None
    charge_state: bytes | None = None

    def model_record(self, *, deployment: bool = False) -> dict[str, Any]:
        """Restore portable weights with the program's declared interface.

        By default, returns the source portable record alongside the archive's
        neighborhood and feature flags for extraction, compression or
        fine-tuning. Set ``deployment=True`` to include the program's effective
        evaluation topology settings so eager restoration reproduces deployed
        predictions.
        """
        if not self.model_json:
            raise ValueError("The deployment records contain no portable weights.")
        record = decode_model_record(
            self.model_json, self.metadata, deployment=deployment
        )
        record.pop("training", None)
        if self.model_def_script is not None:
            record["model_def_script"] = self.model_def_script
        return record

    @property
    def output_def(self) -> ModelOutputDef:
        """Reconstruct the physical outputs without loading model weights."""
        fields = [
            OutputVariableDef(**field) for field in self.metadata["fitting_output_defs"]
        ]
        return ModelOutputDef(FittingOutputDef(fields))


def pme_mesh_spacing(
    metadata: Mapping[str, Any], *, label: str | None = None
) -> float | None:
    """Return the validated PME mesh spacing declared by deployment metadata."""
    prefix = f"{label}: " if label else ""
    topologies = metadata.get("topologies")
    if topologies is None:
        return None
    if not isinstance(topologies, (list, tuple)) or not all(
        isinstance(name, str) for name in topologies
    ):
        raise ValueError(
            f"{prefix}expected 'topologies' to be a list of strings, got {topologies!r}"
        )
    if PME_MESH not in topologies:
        return None
    params = metadata.get("topology_params")
    mesh = params.get(PME_MESH) if isinstance(params, Mapping) else None
    spacing = mesh.get("spacing") if isinstance(mesh, Mapping) else None
    if (
        isinstance(spacing, bool)
        or not isinstance(spacing, (int, float))
        or not math.isfinite(spacing)
        or spacing <= 0.0
    ):
        raise ValueError(
            f"{prefix}topology {PME_MESH!r} requires a finite positive spacing, "
            f"got {spacing!r}"
        )
    return float(spacing)


def decode_model_record(
    model_json: str | bytes,
    metadata: Mapping[str, Any] | None = None,
    *,
    deployment: bool = False,
) -> dict[str, Any]:
    """Decode portable weights with the deployment program's interface."""
    record = traverse_model_dict(json.loads(model_json), record_to_array)
    if metadata is not None:
        # The executable defines the neighborhood and feature interface.
        # Portable weights can have different defaults when used on their own.
        record["lower_input_kind"] = metadata["lower_input_kind"]
        record["bounded_neighbors"] = metadata["bounded_neighbors"]
        record["do_atomic_virial"] = metadata["do_atomic_virial"]
        for key in ("auxiliary_tables", "supports_embedding"):
            if key in metadata:
                record[key] = metadata[key]
        if deployment:
            for key in ("topologies", "topology_params"):
                if key in metadata:
                    record[key] = copy.deepcopy(metadata[key])
    return record


def _deployment_metadata(raw: str | bytes, model_file: str) -> dict[str, Any]:
    """Check the executable graph interface independently of portable weights."""
    suffix = Path(model_file).suffix
    label = f"Invalid {suffix} file '{model_file}'"
    metadata = json.loads(raw)
    if not isinstance(metadata, dict):
        raise ValueError(f"{label}: metadata.json must be an object")
    kind = metadata.get("lower_input_kind")
    if not isinstance(kind, str) or kind not in LOWER_INPUT_KINDS:
        raise ValueError(
            f"{label}: expected lower_input_kind in {sorted(LOWER_INPUT_KINDS)}, got {kind!r}"
        )
    flags = ["do_atomic_virial", "bounded_neighbors"]
    if metadata.get("bounded_neighbors"):
        if kind != "graph" or metadata.get("full_neighbor_list"):
            raise ValueError(f"{label}: incompatible bounded graph declaration")
        # A molecule with no local descriptor consumes coordinates alone.
        if "graph_selection_limit" in metadata or not metadata.get("graph_reads_coord"):
            limit = metadata.get("graph_selection_limit")
            if type(limit) is not int or limit < 0:
                raise ValueError(f"{label}: invalid graph_selection_limit {limit!r}")
            flags.extend(("graph_reads_displacements", "graph_reads_sources"))
    for key in flags:
        if not isinstance(metadata.get(key), bool):
            raise ValueError(
                f"{label}: expected a boolean {key}, got {metadata.get(key)!r}"
            )
    if metadata.get("is_spin"):
        scheme = metadata.get("spin_scheme")
        if scheme not in ("native", "deepspin"):
            raise ValueError(f"{label}: invalid spin_scheme {scheme!r}")
        if (scheme == "deepspin") != ("virtual_scale" in metadata):
            raise ValueError(f"{label}: virtual_scale is required only for deepspin")
    if metadata.get("graph_main_halo") and metadata.get("has_comm_artifact"):
        raise ValueError(f"{label}: conflicting primary and separate halo programs")
    pme_mesh_spacing(metadata, label=label)
    return metadata


def _check_program_inputs(metadata: Mapping[str, Any], model_file: str) -> None:
    """Check the compact graph layout only when loading an executable."""
    if metadata["lower_input_kind"] != CANONICAL_LOWER_KIND:
        return
    for field, expected in (
        *COMPACT_INDEX_LAYOUT.items(),
        ("graph_edge_dtype", "float32"),
        ("canonical_has_long_range", bool(metadata.get("topologies"))),
        ("dim_fparam", 0),
        ("dim_aparam", 0),
    ):
        value = metadata.get(field)
        if type(value) is not type(expected) or value != expected:
            raise ValueError(
                f"Invalid compact graph in {model_file!r}. Expected {field}="
                f"{expected!r}, got {value!r}. Re-freeze the model with "
                "the current DeePMD-kit version."
            )
    for field in (
        "canonical_requires_source_csr",
        "canonical_requires_reciprocal",
        "graph_replicated_domain",
        "graph_main_halo",
    ):
        if not isinstance(metadata.get(field), bool):
            raise ValueError(
                f"Invalid compact graph in {model_file!r}. Expected a boolean "
                f"{field}, got {metadata.get(field)!r}."
            )


def _model_script(raw: str | bytes, model_file: str) -> dict[str, Any] | None:
    """A program without a construction script can still serve predictions."""
    if not raw:
        return None
    script = json.loads(raw)
    if not isinstance(script, dict):
        raise ValueError(
            f"Invalid archive {model_file!r}: model_def_script.json must be an object"
        )
    return script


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


def _descriptor_path(fd: int) -> str | None:
    """Check that the native loader can reopen this file by descriptor."""
    path = f"/dev/fd/{fd}"
    try:
        with open(path, "rb") as probe:
            return path if os.path.sameopenfile(fd, probe.fileno()) else None
    except OSError:
        # The process may run without a mounted descriptor filesystem.
        return None


@contextmanager
def package_file(source: str | bytes) -> Iterator[str]:
    """Keep one archive generation available through all AOTInductor opens.

    Linux can reopen a descriptor independently of its published name.
    Otherwise, stream a private copy with bounded memory. The write handle
    must close before the native loader can reopen the package on Windows.
    """
    if isinstance(source, str) and sys.platform == "linux":
        with open(source, "rb") as stream:
            descriptor = _descriptor_path(stream.fileno())
            if descriptor is not None:
                yield descriptor
                return
    with tempfile.TemporaryDirectory() as directory:
        package = Path(directory) / "model.pt2"
        if isinstance(source, bytes):
            package.write_bytes(source)
        else:
            shutil.copyfile(source, package)
        yield str(package)


def read_archive(
    model_file: str,
    *,
    for_inference: bool = False,
    metadata_only: Callable[[dict[str, Any]], bool] | None = None,
    label: str | None = None,
) -> ArchiveRecords:
    """Read the requested deployment records without deserializing a program.

    Prediction accepts packages without weights and reads any declared
    auxiliary programs. For inspection, the metadata_only predicate can
    finish the read when the stored model definition answers the request.
    Conversion and training require portable weights. A private snapshot
    retains the original path as the diagnostic label.
    """
    label = label or model_file
    suffix = Path(label).suffix
    if suffix not in (".pt2", ".pte"):
        raise ValueError(f"Expected a .pt2 or .pte archive, got {label!r}.")
    with zipfile.ZipFile(model_file) as archive:
        names = set(archive.namelist())
        prefix = (
            _pte_extra_prefix(names, label) if suffix == ".pte" else PT2_EXTRA_PREFIX
        )

        def read(entry: str, *, required: bool = True) -> bytes:
            data = archive.read(entry) if entry in names else b""
            if required and not data:
                raise ValueError(f"Invalid {suffix} file '{label}': missing '{entry}'")
            return data

        metadata = _deployment_metadata(read(prefix + "metadata.json"), label)
        raw_script = read(prefix + "model_def_script.json", required=False)
        script = _model_script(raw_script, label)
        if metadata_only is not None and metadata_only(script or {}):
            return ArchiveRecords(metadata, b"", script)
        if for_inference:
            _check_program_inputs(metadata, label)
        model = read(prefix + "model.json", required=not for_inference)
        checkpoint = None
        charge_state = None
        if for_inference and metadata.get("canonical_checkpoint"):
            checkpoint = read(PT2_BINARY_PREFIX + CHECKPOINT_PROGRAM)
        if for_inference and "charge_state_constants" in metadata:
            # The lower consumes folded tables, so the default condition
            # defines the input width of the separate rebuild program.
            if not metadata.get("default_chg_spin"):
                raise ValueError(
                    f"Invalid .pt2 file '{label}': a charge-state fold "
                    "requires default_chg_spin to define the charge-state width"
                )
            charge_state = read(PT2_BINARY_PREFIX + CHARGE_STATE_PROGRAM)
        return ArchiveRecords(
            metadata,
            model,
            script,
            checkpoint,
            charge_state,
        )


def load_package(source: str | bytes, device: torch.device) -> AOTICompiledModel:
    """Bind the AOTInductor program in a pinned archive or a nested package."""
    from torch.export.pt2_archive import (
        PT2ArchiveReader,
        constants,
    )
    from torch.export.pt2_archive._package import (
        _load_aoti,
    )

    from deepmd.execution.kernels.dispatch import (
        cuda_device,
    )

    package = package_file(source) if isinstance(source, bytes) else nullcontext(source)
    with package as path, cuda_device(device):
        # PT2ArchiveReader checks the format. The program loader checks the
        # execution device without decoding the portable weights a second time.
        with open(path, "rb") as stream, PT2ArchiveReader(stream) as archive:
            version = archive.read_string(constants.ARCHIVE_VERSION_PATH)
            if version != constants.ARCHIVE_VERSION_VALUE:
                raise ValueError(
                    f"Expected PT2 archive version {constants.ARCHIVE_VERSION_VALUE}, "
                    f"got {version}"
                )
        index = device.index if device.index is not None else -1
        return _load_aoti(path, "model", True, 1, index)


def load_pte(model_file: str) -> tuple[torch.export.ExportedProgram, ArchiveRecords]:
    """Load an inference program and its deployment records with CPU storage staging."""
    from deepmd.execution.runtime import (
        torch,
    )

    extra = {"model.json": "", "model_def_script.json": "", "metadata.json": ""}
    # PyTorch accepts a .pt2 path or a seekable stream. Stage the raw
    # storage on CPU independently of the caller's default device.
    with open(model_file, "rb") as stream, torch.device("cpu"):
        program = torch.export.load(stream, extra_files=extra)
    if not extra["metadata.json"]:
        raise ValueError(f"Invalid .pte file '{model_file}': missing 'metadata.json'")
    script = _model_script(extra["model_def_script.json"], model_file)
    metadata = _deployment_metadata(extra["metadata.json"], model_file)
    _check_program_inputs(metadata, model_file)
    return program, ArchiveRecords(metadata, extra["model.json"], script)


@cache
def symbolic_shapes() -> AbstractContextManager[None]:
    """Preserve singleton frames and empty neighborhoods during tracing and placement."""
    from torch.fx.experimental import _config as symbolic_config

    return symbolic_config.patch(backed_size_oblivious=True)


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

    with symbolic_shapes():
        if not host_names:
            return move_to_device_pass(exported, device)
        host_meta = {
            node.name: node.meta["val"]
            for node in exported.graph.nodes
            if node.op == "placeholder" and node.name in host_names
        }
        examples = exported.example_inputs
        moved = move_to_device_pass(exported, device)
        if not host_meta:
            return moved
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
