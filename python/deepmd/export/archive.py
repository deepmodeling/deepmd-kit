# SPDX-License-Identifier: LGPL-3.0-or-later
"""Read deployment programs and restore the semantics of their portable weights."""

from __future__ import (
    annotations,
)

import json
import zipfile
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
    TYPE_CHECKING,
    Any,
)

from deepmd.dpmodel.output_def import (
    FittingOutputDef,
    ModelOutputDef,
    OutputVariableDef,
)
from deepmd.dpmodel.serialization import (
    CANONICAL_LOWER_KIND,
    bounded_neighbors,
    execution_model,
    model_to_array_records,
    network_record,
    read_saved_min_nbor_dist,
    record_to_array,
    traverse_model_dict,
)
from deepmd.utils.citation import (
    model_citation_keys,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
        Mapping,
    )

    import torch

LOWER_INPUT_KINDS = frozenset({"graph", CANONICAL_LOWER_KIND})

# PyTorch decodes extra files as UTF-8. Nested programs contain binary ZIP data.
PT2_EXTRA_PREFIX = "model/extra/"
PT2_BINARY_PREFIX = "model/data/deepmd/"


def archive_extra_files(data: dict, metadata: dict) -> tuple[dict[str, str], list[str]]:
    """Encode the portable snapshot and return the method keys stored alongside it."""
    # Runtime programs, construction parameters and weights have independent
    # entries. Only model variables and the measured distance belong in model.json.
    snapshot = {"model": data["model"]}
    minimum, _ = read_saved_min_nbor_dist(None, data)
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

    def model_record(self) -> dict[str, Any]:
        """Restore the portable model with the program's declared interface."""
        if not self.model_json:
            raise ValueError("The deployment records contain no portable weights.")
        record = decode_model_record(self.model_json, self.metadata)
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


def decode_model_record(
    model_json: str | bytes, metadata: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Decode portable weights with the deployment program's neighborhood."""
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
    return metadata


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


def read_archive(
    model_file: str,
    *,
    for_inference: bool = False,
    metadata_only: Callable[[dict[str, Any]], bool] | None = None,
) -> ArchiveRecords:
    """Read the requested deployment records without deserializing a program.

    Prediction accepts packages without weights and reads any declared
    auxiliary programs. For inspection, the metadata_only predicate can
    finish the read when the stored model definition answers the request.
    Conversion and training require portable weights.
    """
    suffix = Path(model_file).suffix
    if suffix not in (".pt2", ".pte"):
        raise ValueError(f"Expected a .pt2 or .pte archive, got {model_file!r}.")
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

        metadata = _deployment_metadata(read(prefix + "metadata.json"), model_file)
        raw_script = read(prefix + "model_def_script.json", required=False)
        script = _model_script(raw_script, model_file)
        if metadata_only is not None and metadata_only(script or {}):
            return ArchiveRecords(metadata, b"", script)
        model = read(prefix + "model.json", required=not for_inference)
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
            script,
            checkpoint,
            charge_state,
        )


def load_pte(model_file: str) -> tuple[torch.export.ExportedProgram, ArchiveRecords]:
    """Load an inference program and its deployment records with CPU storage staging."""
    import torch

    extra = {"model.json": "", "model_def_script.json": "", "metadata.json": ""}
    # PyTorch accepts a .pt2 path or a seekable stream. Stage the raw
    # storage on CPU independently of the caller's default device.
    with open(model_file, "rb") as stream, torch.device("cpu"):
        program = torch.export.load(stream, extra_files=extra)
    if not extra["metadata.json"]:
        raise ValueError(f"Invalid .pte file '{model_file}': missing 'metadata.json'")
    script = _model_script(extra["model_def_script.json"], model_file)
    metadata = _deployment_metadata(extra["metadata.json"], model_file)
    return program, ArchiveRecords(metadata, extra["model.json"], script)


def serialize_model(model: torch.nn.Module, model_def_script: dict | None) -> dict:
    """Snapshot the selected model, its construction parameters and neighbor statistic."""
    from deepmd.dpmodel.model.base_model import (
        model_uses_bounded_neighbors,
    )
    from deepmd.execution.programs.contract import (
        model_supports_embedding,
    )

    record = {
        "model": model.serialize(),
        "model_def_script": model_def_script,
        "lower_input_kind": "graph",
        "bounded_neighbors": model_uses_bounded_neighbors(model),
        "supports_embedding": model_supports_embedding(model),
    }
    minimum = model.get_min_nbor_dist()
    if minimum is not None:
        record["min_nbor_dist"] = float(minimum)
    return record


def bind_eager_state(model: torch.nn.Module, record: dict) -> None:
    """Restore the selected neighborhood and distance statistic on a live model."""
    restore_neighborhood(model, bounded_neighbors(record))
    minimum, _ = read_saved_min_nbor_dist(model, record)
    if minimum is not None:
        model.min_nbor_dist = minimum


def deserialize_export_weights(
    record: dict, *, restore_network: bool = False
) -> torch.nn.Module:
    """Load the embedding weights before applying a program's neighbor selection."""
    from deepmd.execution.bindings.models import (
        BaseModel,
    )

    data = (
        network_record(record["model"]) if restore_network else execution_model(record)
    )
    model = BaseModel.deserialize(data)
    # A portable record can restrict feature access. The restriction belongs
    # to the restored model even when a caller later requests another layout.
    declared = record.get("supports_embedding")
    if declared is not None and not isinstance(declared, bool):
        raise ValueError("Expected a boolean 'supports_embedding' in the model record.")
    if declared is False:
        model.embedding_enabled = False
    return model


def restore_neighborhood(model: torch.nn.Module, bounded: bool | None) -> None:
    """Apply a program's selection to the head before folding or tabulation."""
    from deepmd.dpmodel.model.base_model import (
        model_uses_bounded_neighbors,
    )
    from deepmd.execution.descriptors.base_descriptor import (
        GraphLowerState,
    )

    # A composition can already have the declared neighborhood with
    # independent child choices. Only an explicit override needs rebinding.
    if bounded is None or bounded == model_uses_bounded_neighbors(model):
        return
    if bounded and model.atomic_model.requires_full_neighbor_list():
        raise ValueError(
            f"{type(model).__name__} requires all neighbors within the cutoff "
            "and cannot use lower_kind='nlist'."
        )
    if bounded:
        for descriptor in model.modules():
            if (
                isinstance(descriptor, GraphLowerState)
                and descriptor.uses_graph_lower()
            ):
                descriptor.disable_graph_lower()
    if bounded != model_uses_bounded_neighbors(model):
        neighborhood = "bounded" if bounded else "full"
        raise ValueError(
            f"{type(model).__name__} cannot evaluate the recorded {neighborhood} neighborhood."
        )


def deserialize_export_model(
    record: dict, *, restore_network: bool = False
) -> torch.nn.Module:
    """Restore portable weights with the selected program's neighborhood.

    The executable uses its declared embedding and neighborhood. Training
    and tabulation restore the underlying network and unfused fitting offsets instead.
    """
    model = deserialize_export_weights(record, restore_network=restore_network)
    bind_eager_state(model, record)
    if restore_network:
        _restore_training_bias(model, record)
    return model


def _restore_training_bias(model: torch.nn.Module, record: dict) -> None:
    """Recover the fitting offsets before transferring any element rows."""
    import torch

    from deepmd.config.output_bias import (
        preset_assigns,
    )
    from deepmd.dpmodel.model.expert_merge import (
        learned_atomic_models,
    )
    from deepmd.execution.bindings.vacuum import (
        static_vacuum_bias,
    )

    biases = (record.get("@variables") or {}).get("unfolded_bias", {})
    script = record.get("model_def_script") or {}
    references = [
        part.get("fitting_net", {}).get("vacuum_ref", False)
        for part in script.get("models", (script,))
        if "descriptor" in part
    ]
    for index, atomic in enumerate(learned_atomic_models(model.atomic_model)):
        fitting = atomic.fitting_net
        bias = biases.get(str(index))
        if bias is None and not (
            index < len(references)
            and references[index]
            and not fitting.vacuum_ref
            and fitting.uniform_conditioning()
            and preset_assigns(atomic.preset_out_bias, fitting.var_name)
        ):
            continue
        folded = fitting.bias_atom_e
        fitting.vacuum_ref = True
        atomic.init_vacuum_conditions()
        if bias is not None:
            fitting.bias_atom_e = folded.new_tensor(bias)
        else:
            # For a record carrying only B - R, folding zero under the
            # original reference conditions yields -R, including site terms.
            fitting.bias_atom_e = torch.zeros_like(folded)
            fitting.bias_atom_e = folded - static_vacuum_bias(atomic)


@contextmanager
def symbolic_shapes() -> Iterator[None]:
    """Preserve singleton frames and empty neighborhoods during tracing and placement."""
    from torch.fx.experimental import _config as symbolic_config

    with symbolic_config.patch(backed_size_oblivious=True):
        yield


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
