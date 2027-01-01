# SPDX-License-Identifier: LGPL-3.0-or-later
"""Read deployment programs and restore the semantics of their portable weights."""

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
    bounded_neighbors,
    execution_model,
    network_record,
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


def decode_model_record(
    model_json: str | bytes, metadata: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Decode portable weights with the deployment program's neighborhood."""
    record = traverse_model_dict(json.loads(model_json), record_to_array)
    if metadata is not None:
        # The portable record may describe a different source ABI. A .pte
        # without either declaration uses a selected neighbor list.
        record["lower_input_kind"] = metadata.get(
            "lower_input_kind", record.get("lower_input_kind", "nlist")
        )
        record["bounded_neighbors"] = metadata.get(
            "bounded_neighbors", bounded_neighbors(record)
        )
        for key in ("auxiliary_tables", "supports_embedding"):
            if key in metadata:
                record[key] = metadata[key]
    return record


def _bind_pte_tables(
    metadata: dict[str, Any],
    model_json: str | bytes,
    model_file: str,
    program: torch.export.ExportedProgram | None = None,
) -> None:
    """Resolve unmarked tables from the constants of the actual program.

    A type lookup traces as ordinary indexing, so neither the input layout
    nor a search for tabulation operators identifies the executed network.
    Both the table and its complete values survive in a lookup program.
    """
    if "bounded_neighbors" in metadata or "auxiliary_tables" in metadata:
        return
    if (
        b'"compress"' if isinstance(model_json, bytes) else '"compress"'
    ) not in model_json:
        return

    tables: list[torch.Tensor] = []

    def collect(fields: dict) -> dict:
        variables = fields.get("compress")
        if isinstance(variables, dict):
            values = variables.get("@variables", {})
            for table in (
                values.get("type_embd_data"),
                *values.get("compress_data", ()),
            ):
                if isinstance(table, dict) and table.get("@is_variable"):
                    array = record_to_array(table)
                    if array.size:
                        tables.append(torch.from_numpy(array))
        return fields

    json.loads(model_json, object_hook=collect)
    if not tables:
        return
    if program is None:
        from deepmd.pt_expt.kernels.utils import (
            ensure_exported_kernels,
        )

        ensure_exported_kernels()
        with torch.device("cpu"):
            program = torch.export.load(model_file)
    constants = (*program.state_dict.values(), *program.constants.values())
    metadata["auxiliary_tables"] = not any(
        isinstance(value, torch.Tensor)
        and value.shape == table.shape
        and torch.equal(value, table)
        for table in tables
        for value in constants
    )


def _bind_spin_metadata(
    metadata: dict[str, Any], model_json: str | bytes, script: dict | None
) -> None:
    """Resolve the spin representation from physical model data."""
    from deepmd.dpmodel.spin import (
        Spin,
        is_native_spin_scheme,
    )

    if metadata.get("spin_scheme") == "native":
        return
    if metadata.get("virtual_scale") is not None:
        metadata["spin_scheme"] = "deepspin"
        return
    # A virtual-site program may store its offsets only in the construction
    # parameters or the portable model. Its lower alone cannot identify spin.
    spin = (script or {}).get("spin") or {}
    scale = spin.get("virtual_scale")
    native = is_native_spin_scheme(spin.get("scheme"))
    if scale is None and not native and model_json:
        model = json.loads(model_json)["model"]
        native = model.get("type") == "native_spin"
        scale = (model.get("spin") or {}).get("virtual_scale")
    if native:
        metadata["spin_scheme"] = "native"
        return
    if scale is None:
        raise ValueError(
            "Virtual-spin neighbor selection requires virtual_scale in "
            "the archive metadata, model definition or portable weights."
        )
    metadata["spin_scheme"] = "deepspin"
    sites = Spin(use_spin=metadata["use_spin"], virtual_scale=scale)
    metadata["virtual_scale"] = sites.get_virtual_scale_mask().tolist()


def _deployment_metadata(
    raw: str | bytes,
    model_file: str,
    model_json: str | bytes,
    script: dict | None,
    *,
    for_inference: bool,
    program: torch.export.ExportedProgram | None = None,
) -> dict[str, Any]:
    """Resolve portable table usage and validate required program metadata."""
    suffix = Path(model_file).suffix
    label = f"Invalid {suffix} file '{model_file}'"
    metadata = json.loads(raw) if raw else {}
    if not isinstance(metadata, dict):
        raise ValueError(f"{label}: metadata.json must be an object")
    if suffix == ".pte":
        _bind_pte_tables(metadata, model_json, model_file, program)
        if not for_inference:
            return metadata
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
            record = decode_model_record(model_json, metadata)
            model = deserialize_export_model(record)
            metadata = collect_common_graph_metadata(model, lower_kind=kind) | metadata
    metadata["bounded_neighbors"] = bounded_neighbors(metadata)
    if for_inference and metadata["bounded_neighbors"] != (kind == "nlist"):
        raise ValueError(f"{label}: unsupported neighborhood for {kind!r} program")
    if for_inference and metadata.get("is_spin"):
        _bind_spin_metadata(metadata, model_json, script)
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
    """Read deployment records, consulting a program only for unmarked tables.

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
        model = read(prefix + "model.json", required=not for_inference)
        raw_script = read(prefix + "model_def_script.json", required=False)
        script = json.loads(raw_script) if raw_script else None
        metadata = _deployment_metadata(
            raw, model_file, model, script, for_inference=for_inference
        )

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
    extra = {"model.json": "", "model_def_script.json": "", "metadata.json": ""}
    # The caller's default device must not affect raw storage reconstruction.
    with torch.device("cpu"):
        program = torch.export.load(model_file, extra_files=extra)
    if not extra["metadata.json"]:
        raise ValueError(f"Invalid .pte file '{model_file}': missing 'metadata.json'")
    raw_script = extra["model_def_script.json"]
    script = json.loads(raw_script) if raw_script else None
    metadata = _deployment_metadata(
        extra["metadata.json"],
        model_file,
        extra["model.json"],
        script,
        for_inference=True,
        program=program,
    )
    return program, ArchiveRecords(metadata, extra["model.json"], script)


def deserialize_export_weights(
    record: dict, *, restore_network: bool = False
) -> torch.nn.Module:
    """Load the embedding weights before applying a program's neighbor selection."""
    data = (
        network_record(record["model"]) if restore_network else execution_model(record)
    )
    if data.get("type") == "spin_ener":
        from deepmd.pt_expt.model.spin_model import (
            SpinModel,
        )

        return SpinModel.deserialize(data)

    from deepmd.pt_expt.model.model import (
        BaseModel,
    )

    return BaseModel.deserialize(data)


def bind_export_neighborhood(model: torch.nn.Module, record: dict) -> bool | None:
    """Apply and return the source program's selection, if declared."""
    from deepmd.pt_expt.descriptor.base_descriptor import (
        GraphLowerState,
    )
    from deepmd.pt_expt.model.graph_lower import (
        model_uses_bounded_neighbors,
    )

    kind = record.get("lower_input_kind")
    if kind not in (None, "auto") and kind not in LOWER_INPUT_KINDS:
        raise ValueError(f"Unsupported lower_input_kind {kind!r}.")
    bounded = bounded_neighbors(record)
    if bounded is not None and bounded != model_uses_bounded_neighbors(model):
        # An explicit program may override the source model's default.
        # Preserve independent child choices when the composition already
        # evaluates the declared neighborhood.
        for descriptor in model.modules():
            if isinstance(descriptor, GraphLowerState):
                descriptor.restore_neighborhood(bounded)
    return bounded


def deserialize_export_model(
    record: dict, *, restore_network: bool = False
) -> torch.nn.Module:
    """Restore portable weights with the selected program's neighborhood.

    The executable uses its declared embedding and neighborhood. Training
    and tabulation restore the underlying network and unfused fitting offsets instead.
    """
    model = deserialize_export_weights(record, restore_network=restore_network)
    bind_export_neighborhood(model, record)
    if restore_network:
        _restore_training_bias(model, record)
    return model


def _restore_training_bias(model: torch.nn.Module, record: dict) -> None:
    """Recover the fitting offsets before transferring any element rows."""
    from deepmd.config.output_bias import (
        preset_assigns,
    )
    from deepmd.dpmodel.model.expert_merge import (
        learned_atomic_models,
    )
    from deepmd.pt_expt.model.vacuum import (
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
