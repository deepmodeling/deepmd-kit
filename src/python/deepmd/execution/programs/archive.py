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
    ExitStack,
    contextmanager,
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
    Literal,
)

import numpy as np

from deepmd.dpmodel.charge_state import (
    CHARGE_STATE_TABLE_RANGES,
    CHARGE_STATE_WIDTH,
    validate_charge_state,
)
from deepmd.dpmodel.neighbor.graph import (
    ALL_PAIRS,
    PME_MESH,
)
from deepmd.dpmodel.output_def import (
    FittingOutputDef,
    ModelOutputDef,
    OutputVariableDef,
)
from deepmd.dpmodel.precision import (
    VALID_PRECISION,
)
from deepmd.dpmodel.serialization import (
    CANONICAL_LOWER_KIND,
    array_to_record,
    read_saved_min_nbor_dist,
    record_to_array,
    traverse_model_dict,
)
from deepmd.execution.programs.layout import (
    check_layout,
)
from deepmd.numeric import (
    is_finite_number,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )
    from contextlib import (
        AbstractContextManager,
    )
    from typing import (
        BinaryIO,
    )

    import torch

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

    # The JSON encoder accepts some NumPy scalars as Python numbers, losing
    # their dtype. Preserve those leaves explicitly. Expanding each array
    # only on demand limits the lifetime of Python lists to a single tensor.
    def scalar_record(value: Any) -> Any:
        return array_to_record(value) if isinstance(value, np.generic) else value

    keys = model_citation_keys(snapshot["model"])
    files = {
        "metadata.json": json.dumps({**metadata, "citation_keys": keys}),
        "model_def_script.json": json.dumps(data.get("model_def_script") or {}),
        "model.json": json.dumps(
            traverse_model_dict(snapshot, scalar_record),
            default=array_to_record,
            separators=(",", ":"),
        ),
    }
    return files, keys


def write_pt2_entries(
    package: str,
    extra_files: Mapping[str, str],
    programs: Mapping[str, Path],
) -> None:
    """Append text records and nested binary programs to the staged archive."""
    # Keep executable entries directly accessible. Compress JSON in bounded
    # blocks to avoid a second full-size byte string for the portable weights.
    block = 1 << 20
    with zipfile.ZipFile(
        package, "a", compression=zipfile.ZIP_DEFLATED, compresslevel=1
    ) as archive:
        for name, data in extra_files.items():
            with archive.open(
                PT2_EXTRA_PREFIX + name,
                "w",
                force_zip64=len(data) >= zipfile.ZIP64_LIMIT,
            ) as stream:
                for start in range(0, len(data), block):
                    stream.write(data[start : start + block].encode())
        for name, program in programs.items():
            archive.write(
                program, PT2_BINARY_PREFIX + name, compress_type=zipfile.ZIP_STORED
            )


@dataclass(frozen=True)
class ArchiveRecords:
    """Deployment metadata, encoded portable weights and optional nested programs."""

    metadata: dict[str, Any]
    model_json: str | bytes | ArchiveMember
    model_def_script: dict[str, Any] | None
    package: PackageFile | None = None
    checkpoint: ArchiveMember | None = None
    charge_state: ArchiveMember | None = None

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
    model_json: str | bytes | ArchiveMember,
    metadata: Mapping[str, Any] | None = None,
    *,
    deployment: bool = False,
) -> dict[str, Any]:
    """Decode portable weights with the deployment program's interface."""
    if isinstance(model_json, ArchiveMember):
        with model_json.open() as stream:
            model_json = stream.read()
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


def _check_spin(metadata: Mapping[str, Any], label: str) -> None:
    """Validate the per-type flags and the displacements used by the graph."""
    magnetic = metadata.get("is_spin", False)
    if not isinstance(magnetic, bool):
        raise ValueError(f"{label}: expected a boolean is_spin")
    if "virtual_site_wrap" in metadata and (
        metadata.get("spin_scheme") != "deepspin"
        or not isinstance(metadata["virtual_site_wrap"], bool)
    ):
        raise ValueError(f"{label}: virtual_site_wrap must be a DeepSpin boolean")
    if not magnetic:
        if {
            "spin_scheme",
            "virtual_scale",
            "use_spin",
            "ntypes_spin",
        } & metadata.keys():
            raise ValueError(f"{label}: spin inputs require is_spin")
        return
    scheme = metadata.get("spin_scheme")
    if scheme not in ("native", "deepspin"):
        raise ValueError(f"{label}: invalid spin_scheme {scheme!r}")
    if (scheme == "deepspin") != ("virtual_scale" in metadata):
        raise ValueError(f"{label}: virtual_scale is required only for deepspin")
    flags = metadata.get("use_spin")
    count = metadata.get("ntypes_spin")
    names = metadata.get("type_map")
    if (
        not isinstance(flags, list)
        or not isinstance(names, list)
        or len(flags) != len(names)
        or len(flags) != metadata.get("ntypes")
        or not all(isinstance(x, bool) for x in flags)
        or type(count) is not int
        or count != sum(flags)
    ):
        raise ValueError(f"{label}: use_spin disagrees with ntypes or ntypes_spin")
    if scheme == "deepspin":
        scales = metadata["virtual_scale"]
        if (
            not isinstance(scales, list)
            or len(scales) != len(flags)
            or any(
                type(scale) not in (int, float)
                or not math.isfinite(scale)
                or (not enabled and scale != 0)
                for scale, enabled in zip(scales, flags, strict=True)
            )
        ):
            raise ValueError(
                f"{label}: invalid virtual_scale for the declared spin types"
            )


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
    _check_spin(metadata, label)
    if metadata.get("graph_main_halo") and metadata.get("has_comm_artifact"):
        raise ValueError(f"{label}: conflicting primary and separate halo programs")
    pme_mesh_spacing(metadata, label=label)
    return metadata


def _check_program_inputs(metadata: Mapping[str, Any], model_file: str) -> None:
    """Check the graph declarations required to bind an executable."""
    names = metadata.get("type_map")
    if (
        not isinstance(names, list)
        or type(metadata.get("ntypes")) is not int
        or len(names) != metadata["ntypes"]
        or not all(isinstance(name, str) for name in names)
    ):
        raise ValueError(f"Expected one name per atom type in {model_file!r}.")
    cutoff = metadata.get("rcut")
    if not is_finite_number(cutoff) or cutoff < 0:
        raise ValueError(f"Expected a finite nonnegative rcut in {model_file!r}.")
    flags = [
        "is_spin",
        "has_message_passing",
        "graph_reads_owner",
        "graph_main_halo",
        "has_comm_artifact",
    ]
    if metadata["lower_input_kind"] == "graph":
        flags.append("graph_source_csr")
    if metadata["bounded_neighbors"]:
        flags.append("graph_reads_coord")
    if "graph_reads_n_global" in metadata:
        flags.append("graph_reads_n_global")
        if metadata["graph_reads_n_global"]:
            flags.append("graph_neutral_requires_n_global")
    for field in flags:
        if not isinstance(metadata.get(field), bool):
            raise ValueError(
                f"Invalid graph in {model_file!r}: expected a boolean {field}."
            )
    for field in ("dim_fparam", "dim_aparam", "dim_chg_spin"):
        value = metadata.get(field)
        if type(value) is not int or value < 0:
            raise ValueError(f"Invalid {field} in {model_file!r}.")
    if metadata["bounded_neighbors"]:
        if metadata.get("graph_coord_dtype") not in ("float32", "float64"):
            raise ValueError(f"Invalid graph_coord_dtype in {model_file!r}.")
        if metadata["graph_source_csr"] or metadata["graph_main_halo"]:
            raise ValueError(
                f"Unexpected CSR or halo in bounded graph in {model_file!r}."
            )
        if metadata.get("spin_scheme") == "deepspin" and not metadata.get(
            "graph_reads_displacements"
        ):
            raise ValueError(
                f"DeepSpin requires strain displacements in {model_file!r}."
            )
    elif (
        metadata["graph_reads_owner"]
        or metadata.get("spin_scheme") == "deepspin"
        or "graph_selection_limit" in metadata
        or metadata.get("graph_reads_coord")
    ):
        raise ValueError(
            f"Unexpected bounded inputs in a full graph in {model_file!r}."
        )
    compact = metadata["lower_input_kind"] == CANONICAL_LOWER_KIND
    main_exchange = compact or metadata.get("spin_scheme") == "native"
    if (metadata["graph_main_halo"] and not main_exchange) or (
        metadata["has_comm_artifact"] and main_exchange
    ):
        raise ValueError(
            f"Feature exchange does not match the graph layout in {model_file!r}."
        )
    if not compact:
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


class PackageFile:
    """Pin a published package for primary execution and deferred member reads.

    Independent opens give each thread and forked process a separate cursor.
    A descriptor path remains valid after atomic replacement on Linux. Other
    platforms use a private copy whose lifetime includes deferred loads.
    """

    def __init__(self, source: str) -> None:
        self._files = ExitStack()
        stream = self._files.enter_context(open(source, "rb"))
        if sys.platform == "linux":
            descriptor = _descriptor_path(stream.fileno())
            if descriptor is not None:
                self.path = descriptor
                return
        # A forked child may close its inherited session independently.
        # Only the process that owns the copy removes the backing file.
        owner = os.getpid()

        def remove_copy(path: str) -> None:
            if os.getpid() == owner:
                Path(path).unlink(missing_ok=True)

        with tempfile.NamedTemporaryFile(suffix=".pt2", delete=False) as copy_file:
            self.path = copy_file.name
            self._files.callback(remove_copy, self.path)
            shutil.copyfileobj(stream, copy_file, length=1 << 20)
        stream.close()

    def __del__(self) -> None:
        self._files.close()


@dataclass(frozen=True)
class ArchiveMember:
    """One deferred record of a specific package generation."""

    package: PackageFile
    name: str

    @contextmanager
    def open(self) -> Iterator[BinaryIO]:
        """Keep the package available while the member stream is open."""
        with (
            zipfile.ZipFile(self.package.path) as archive,
            archive.open(self.name) as stream,
        ):
            yield stream


def _check_charge_state(metadata: Mapping[str, Any], label: str) -> None:
    """Validate the rows addressed by the prediction or table rebuild program."""
    width = metadata["dim_chg_spin"]
    rebuild = "charge_state_constants" in metadata
    if not width and not rebuild:
        return
    if width != (0 if rebuild else CHARGE_STATE_WIDTH):
        raise ValueError(f"Invalid dim_chg_spin {width} in {label!r}.")
    expected = [list(bounds) for bounds in CHARGE_STATE_TABLE_RANGES]
    ranges = metadata.get("chg_spin_table_ranges")
    if ranges != expected or any(
        type(value) is not int for bounds in ranges for value in bounds
    ):
        raise ValueError(
            f"Expected integer chg_spin_table_ranges {expected} in {label!r}."
        )
    default = metadata.get("default_chg_spin")
    if default is None and not rebuild and "default_chg_spin" in metadata:
        return
    if (
        not isinstance(default, list)
        or len(default) != CHARGE_STATE_WIDTH
        or any(type(value) not in (int, float) for value in default)
    ):
        raise ValueError(f"Invalid default_chg_spin in {label!r}.")
    validate_charge_state(default)


def _check_programs(metadata: Mapping[str, Any], label: str) -> None:
    """Validate tensor order, output arity and device before binding a program."""
    _check_program_inputs(metadata, label)
    if Path(label).suffix == ".pte":
        if "charge_state_constants" in metadata:
            raise ValueError(
                f"Only .pt2 packages can rebuild charge tables, got {label!r}."
            )
        if metadata.get("canonical_checkpoint"):
            raise ValueError(
                f"Only .pt2 packages can include a checkpointed program, got {label!r}."
            )
        if metadata.get("has_comm_artifact"):
            raise ValueError(
                f"Only .pt2 packages can include a communication program, got {label!r}."
            )
    _check_charge_state(metadata, label)
    primary = metadata.get("program_layout")
    device = primary.get("device") if isinstance(primary, dict) else None
    if device not in ("cpu", "cuda"):
        raise ValueError(
            f"Expected a CPU or CUDA deployment target for {label!r}, "
            f"got {device!r}. Re-freeze the model with the current DeePMD-kit."
        )
    keys = metadata.get("output_keys")
    if (
        not isinstance(keys, list)
        or not keys
        or not all(isinstance(key, str) and key for key in keys)
        or len(set(keys)) != len(keys)
    ):
        raise ValueError(f"Invalid output_keys in {label!r}.")
    edge_dtype = metadata.get("graph_edge_dtype")
    if not isinstance(edge_dtype, str) or edge_dtype not in VALID_PRECISION - {
        "default"
    }:
        raise ValueError(f"Invalid graph_edge_dtype in {label!r}.")
    # Periodic deployment binds PME after the isolated-frame pair list.
    # A compact graph receives one cell regardless of the topology names.
    if "topologies" in metadata and metadata["topologies"] not in (
        [ALL_PAIRS],
        [ALL_PAIRS, PME_MESH],
    ):
        raise ValueError(f"Invalid topology order in {label!r}.")
    check_layout(metadata, "program_layout", label)
    if "canonical_checkpoint" in metadata:
        profile = metadata["canonical_checkpoint"]
        if (
            metadata["lower_input_kind"] != CANONICAL_LOWER_KIND
            or device != "cuda"
            or not isinstance(profile, dict)
        ):
            raise ValueError(f"Invalid canonical_checkpoint in {label!r}.")
        for variant in ("standard", "checkpoint"):
            costs = [
                profile.get(f"{variant}_bytes_per_{axis}") for axis in ("node", "edge")
            ]
            if not all(
                is_finite_number(cost) and cost >= 0 for cost in costs
            ) or not any(costs):
                raise ValueError(f"Invalid {variant} memory estimate in {label!r}.")
        check_layout(metadata, "checkpoint_layout", label)
    if metadata.get("has_comm_artifact"):
        check_layout(metadata, "comm_layout", label, exchange=True)
    if "charge_state_constants" in metadata:
        constants = metadata["charge_state_constants"]
        if (
            not isinstance(constants, list)
            or not constants
            or not all(isinstance(name, str) for name in constants)
        ):
            raise ValueError(f"Invalid charge_state_constants in {label!r}.")
        if metadata.get("canonical_checkpoint") or metadata.get("has_comm_artifact"):
            raise ValueError(
                f"Charge updates require a single prediction program in {label!r}."
            )
        check_layout(metadata, "charge_state_layout", label)


def _require_pt2_members(
    archive: zipfile.ZipFile,
    names: set[str],
    metadata: Mapping[str, Any],
    model_file: str,
) -> None:
    """Verify that every nested program declared by metadata is present and non-empty."""
    for enabled, entry in (
        (metadata.get("canonical_checkpoint"), CHECKPOINT_PROGRAM),
        (metadata.get("has_comm_artifact"), COMM_PROGRAM),
        ("charge_state_constants" in metadata, CHARGE_STATE_PROGRAM),
    ):
        if not enabled:
            continue
        name = PT2_BINARY_PREFIX + entry
        if name not in names or not archive.getinfo(name).file_size:
            raise ValueError(f"Invalid .pt2 file '{model_file}': missing '{name}'")


def read_archive(
    model_file: str,
    *,
    mode: Literal["weights", "inspect", "inference"] = "weights",
    metadata_only: Callable[[dict[str, Any]], bool] | None = None,
) -> ArchiveRecords:
    """Read the requested deployment records without deserializing a program.

    Weight extraction only requires the model record. Inspection verifies
    the deployment layout and companion programs without binding an executable.
    Inference pins each compiled package so deferred reads use the same model
    generation. The metadata callback can omit weight reads for inspection.
    """
    if mode not in ("weights", "inspect", "inference"):
        raise ValueError(f"Unknown archive read mode {mode!r}.")
    suffix = Path(model_file).suffix
    if suffix not in (".pt2", ".pte"):
        raise ValueError(f"Expected a .pt2 or .pte archive, got {model_file!r}.")
    package = (
        PackageFile(model_file) if mode == "inference" and suffix == ".pt2" else None
    )
    with zipfile.ZipFile(
        package.path if package is not None else model_file
    ) as archive:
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

        metadata = _deployment_metadata(read(prefix + "metadata.json"), model_file)
        raw_script = read(prefix + "model_def_script.json", required=False)
        script = _model_script(raw_script, model_file)
        if mode != "weights":
            _check_programs(metadata, model_file)
            if suffix == ".pt2":
                _require_pt2_members(archive, names, metadata, model_file)
        if (metadata_only is None and mode == "inspect") or (
            metadata_only is not None and metadata_only(script or {})
        ):
            return ArchiveRecords(metadata, b"", script)
        model_name = prefix + "model.json"
        if package is None:
            return ArchiveRecords(
                metadata, read(model_name, required=mode == "weights"), script
            )

        weights: bytes | ArchiveMember = (
            ArchiveMember(package, model_name)
            if model_name in names and archive.getinfo(model_name).file_size
            else b""
        )
        return ArchiveRecords(
            metadata,
            weights,
            script,
            package=package,
            checkpoint=ArchiveMember(package, PT2_BINARY_PREFIX + CHECKPOINT_PROGRAM)
            if metadata.get("canonical_checkpoint")
            else None,
            charge_state=ArchiveMember(
                package, PT2_BINARY_PREFIX + CHARGE_STATE_PROGRAM
            )
            if "charge_state_constants" in metadata
            else None,
        )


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
    _check_programs(metadata, model_file)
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
