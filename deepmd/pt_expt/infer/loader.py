# SPDX-License-Identifier: LGPL-3.0-or-later
"""Model loading and lazy access to exportable PyTorch weights."""

import io
import json
from collections.abc import (
    Callable,
)
from copy import (
    deepcopy,
)
from dataclasses import (
    dataclass,
)
from functools import (
    cached_property,
)
from itertools import (
    chain,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

from deepmd.config.branches import (
    CheckpointHead,
    resolve_checkpoint_head,
)
from deepmd.dpmodel.model.base_model import (
    graph_model,
)
from deepmd.dpmodel.neighbor.graph import (
    unflatten_topologies,
)
from deepmd.dpmodel.output_def import (
    FittingOutputDef,
    ModelOutputDef,
    OutputVariableDef,
)
from deepmd.infer.deep_eval import (
    FeatureEvaluator,
)
from deepmd.pt_expt.checkpoint import (
    load_model_state,
)
from deepmd.pt_expt.export import (
    serialization,
)
from deepmd.pt_expt.export.archive import (
    ArchiveRecords,
    decode_model_record,
    deserialize_export_weights,
    load_pte,
    place_program,
    read_archive,
)
from deepmd.pt_expt.infer.charge_state import (
    ChargeStateFold,
)
from deepmd.pt_expt.kernels.utils import (
    backend_device,
    kernel_target,
)
from deepmd.pt_expt.model.graph_lower import (
    model_supports_embedding,
    model_uses_bounded_neighbors,
    resolve_eager_lower,
)
from deepmd.pt_expt.neighbor.canonical_graph import (
    CANONICAL_LOWER_KIND,
)

if TYPE_CHECKING:
    from torch._inductor.package import (
        AOTICompiledModel,
    )


@dataclass(frozen=True)
class GraphFreezer:
    """The selected head's portable weights before target-specific compression."""

    device: torch.device
    record: dict[str, Any]
    compress: bool

    def __call__(self, output: str) -> list[str]:
        from deepmd.pt_expt.export.compress import (
            compress_model,
        )

        with kernel_target(self.device):
            if self.compress:
                return compress_model(
                    serialization.deserialize_model(self.record),
                    output,
                    model_def_script=self.record["model_def_script"],
                    with_comm=False,
                )
            return serialization.deserialize_to_file(
                output,
                self.record,
                lower_kind="auto",
                with_comm=False,
                do_atomic_virial=True,
            )


def _load_package(source: str | bytes, device: torch.device) -> "AOTICompiledModel":
    """Bind an on-disk or nested AOTInductor package to the selected device."""
    from torch._inductor import (
        aoti_load_package,
    )

    return aoti_load_package(
        io.BytesIO(source) if isinstance(source, bytes) else source,
        run_single_threaded=True,
        device_index=device.index if device.index is not None else -1,
    )


class BoxedGraph:
    """Resolve a flat tensor input and named output schema once per package."""

    def __init__(
        self,
        package: "AOTICompiledModel",
        device: torch.device,
        checkpoint: bytes | None = None,
    ) -> None:
        from torch.utils import (
            _pytree,
        )

        self._checkpoint = checkpoint
        self.device = device
        self.loader = package.loader
        spec = _pytree.treespec_loads(self.loader.get_call_spec()[1])
        self.indices = _pytree.tree_unflatten(list(range(spec.num_leaves)), spec)

    def __call__(self, *args: torch.Tensor | None) -> dict[str, torch.Tensor]:
        # boxed_run steals the list. The persistent inputs keep their owners.
        out = self.loader.boxed_run([x for x in args if x is not None])
        return {key: out[i] for key, i in self.indices.items()}

    @cached_property
    def checkpoint(self) -> "BoxedGraph":
        """Load the lower-memory program on the first frame that needs it."""
        if self._checkpoint is None:
            raise RuntimeError("The graph has no checkpointed program")
        runner = _load_package(self._checkpoint, self.device)
        self._checkpoint = None
        return BoxedGraph(runner, self.device)


class LoadedModel(FeatureEvaluator):
    """Load frozen archives and training checkpoints with a common lower interface."""

    _model_json: bytes | str = ""
    _model: torch.nn.Module | None = None

    @property
    def runner(self) -> Callable[..., dict[str, torch.Tensor]]:
        """Return the lower callable of the loaded package or live model."""
        return self._pt2_runner if self._is_pt2 else self.exported_module

    @property
    def eager(self) -> bool:
        """Live models compute derivatives through autograd during evaluation."""
        return self.model_path is None or self.model_path.endswith(".pt")

    def eager_record(self) -> dict[str, Any]:
        """Snapshot the selected head for export or reconstruction on another device."""
        with kernel_target(self._device):
            record = serialization.serialize_model(self._model, self._selected_params)
        # An explicit neighbor limit can override the live model's default.
        record["lower_input_kind"] = self.metadata["lower_input_kind"]
        record["bounded_neighbors"] = self.metadata["bounded_neighbors"]
        record["supports_embedding"] = self._supports_embedding
        return record

    def graph_freezer(self, freeze_requested: bool) -> GraphFreezer | None:
        """Bind a single-domain export without retaining the eager evaluator."""
        from deepmd.pt_expt.export.compress import (
            can_auto_compress,
        )
        from deepmd.pt_expt.model.graph_lower import (
            model_exports_graph_lower,
        )

        if self.metadata["bounded_neighbors"] or not model_exports_graph_lower(
            self._model
        ):
            return None
        if not freeze_requested:
            return GraphFreezer(self._device, {}, False)
        with kernel_target(self._device):
            automatic = can_auto_compress(self._model)
        return GraphFreezer(self._device, self.eager_record(), automatic)

    def _load_model(
        self,
        model_file: str | torch.nn.Module | dict,
        head: CheckpointHead,
        device: str | torch.device | None = None,
    ) -> None:
        self.model_path = model_file if isinstance(model_file, str) else None
        self._device = backend_device(device)
        self._is_pt2 = isinstance(model_file, str) and model_file.endswith(".pt2")
        # Only a compressed ``.pt2`` folds its charge state into constants; a
        # model that reads the condition as an ordinary input needs no rebuild.
        self._charge_state_fold: ChargeStateFold | None = None
        self._dpmodel_charge_state: tuple[float, ...] | None = None

        if isinstance(model_file, (torch.nn.Module, dict)):
            if head is not None:
                raise ValueError("A head can only be selected on a checkpoint")
            self._selected_head = None
            if isinstance(model_file, dict):
                self._model_def_script = deepcopy(
                    model_file.get("model_def_script") or {}
                )
            else:
                script = model_file.get_model_def_script()
                self._model_def_script = json.loads(script) if script else {}
            self._selected_params = self._model_def_script
            with kernel_target(self._device):
                self._init_eager(model_file)
        elif self._is_pt2 or model_file.endswith(".pte"):
            resolve_checkpoint_head(None, head)
            # The graph may refer to custom operators during deserialization.
            from deepmd.pt_expt.kernels.utils import (
                ensure_exported_kernels,
            )

            ensure_exported_kernels()
            if self._is_pt2:
                self._load_pt2(model_file)
            else:
                self._load_pte(model_file)
        elif model_file.endswith(".pt"):
            self._load_pt(model_file, head=head)
        else:
            raise ValueError(
                f"Unsupported model file '{model_file}'. Expected a .pt training "
                "checkpoint or a .pt2 or .pte deployment archive."
            )

        self._is_spin = bool(self.metadata["is_spin"])
        self._rcut = float(self.metadata["rcut"])
        self._type_map = list(self.metadata["type_map"])
        self._sel = list(self.metadata["sel"])
        self._mixed_types = bool(self.metadata["mixed_types"])
        if self.metadata.get("spin_scheme") == "deepspin":
            self._virtual_scale = torch.as_tensor(
                self.metadata["virtual_scale"], dtype=torch.float64, device=self._device
            )
        # The dense lower returns internal names. Graph programs expose
        # public predictions and use the same definitions as eager models.
        if self.metadata["lower_input_kind"] in ("graph", CANONICAL_LOWER_KIND):
            self.graph_outputs = self._model_output_def.translated(
                self.metadata["output_kind"]
            )
            self._OUTPUT_KEYS = {
                field.name: key for key, field in self.graph_outputs.items()
            }
            for name, source in self._RAW_ALIASES.items():
                if source in self._OUTPUT_KEYS:
                    self._OUTPUT_KEYS.setdefault(name, self._OUTPUT_KEYS[source])

    def _restore_weights(
        self, source: torch.nn.Module | dict[str, Any]
    ) -> tuple[torch.nn.Module, str]:
        """Bind the deployment neighborhood independently of feature support."""
        if isinstance(source, torch.nn.Module):
            # A frozen wrapper delegates predictions to the inner model, which
            # owns the graph interface and the recorded neighborhood.
            model = graph_model(source)
            lower = resolve_eager_lower(model, model_uses_bounded_neighbors(model))
            self._supports_embedding = model_supports_embedding(model)
            # Only evaluation modules on the target device can be borrowed.
            # Force derivatives cannot save inference tensors for backward.
            if self.model_path is None and (
                model.training
                or any(
                    t.is_inference() or t.device != self._device
                    for t in chain(model.parameters(), model.buffers())
                )
            ):
                model = serialization.deserialize_model(
                    serialization.serialize_model(model, {})
                )
            return model, lower

        model = deserialize_export_weights(source)
        declared = source.get("supports_embedding")
        support = model_supports_embedding(model, declared=declared)
        if support and source.get("auxiliary_tables"):
            # Both the stored tables and the evaluated network must expose
            # features, regardless of the program's neighborhood.
            stored = deserialize_export_weights({"model": source["model"]})
            support = model_supports_embedding(stored, declared=declared)
        self._supports_embedding = support
        return model, serialization.bind_eager_state(model, source)

    @property
    def _dpmodel(self) -> torch.nn.Module | None:
        """Materialize portable weights only for operations that require them."""
        if self._model is None and self._model_json:
            record = decode_model_record(self._model_json, self.metadata)
            with kernel_target(self._device):
                model, _ = self._restore_weights(record)
                self._model = model.to(self._device).eval()
        return self._model

    def _init_archive(self, records: ArchiveRecords) -> None:
        """Bind the frozen interface without materializing its model weights."""
        self.metadata = records.metadata
        self._model_def_script = records.model_def_script or {}
        # The portable record remains independent of live charge tables
        # and of any replacement of the file at its original path.
        self._model_json = records.model_json
        self._model_output_def = ModelOutputDef(
            FittingOutputDef(
                [
                    OutputVariableDef(**field)
                    for field in self.metadata["fitting_output_defs"]
                ]
            )
        )

    def _load_pte(self, model_file: str) -> None:
        """Load an exported program and place its tensors on the evaluator device."""
        exported, records = load_pte(model_file)
        if any(
            t.device != self._device
            for t in exported.state_dict.values()
            if isinstance(t, torch.Tensor)
        ):
            exported = place_program(
                exported,
                self._device,
                frozenset(records.metadata.get("host_inputs", ())),
            )
        self.exported_module = exported.module()
        self._init_archive(records)

    def _load_pt2(self, model_file: str) -> None:
        """Load the compiled lower and any declared auxiliary programs."""
        records = read_archive(model_file, for_inference=True)
        # Portable weights follow the compiled package's device, even when
        # the evaluator defaults to CUDA and the package targets the CPU.
        package = torch._C._aoti.AOTIModelPackageLoader.load_metadata_from_package(
            model_file, "model"
        )
        if package.get("AOTI_DEVICE_KEY") != "cuda":
            self._device = torch.device("cpu")
        elif self._device.type != "cuda":
            raise ValueError(
                f"'{model_file}' was compiled for a CUDA device, and no CUDA "
                "device is available; freeze it on the CPU to run it there."
            )

        self._init_archive(records)
        runner = _load_package(model_file, self._device)
        self.exported_module = None
        if records.charge_state is not None:
            self._charge_state_fold = ChargeStateFold(
                self.metadata,
                runner,
                _load_package(records.charge_state, self._device),
                self._device,
            )
        self._pt2_runner = runner
        if self.metadata["lower_input_kind"] in ("graph", CANONICAL_LOWER_KIND):
            self._pt2_runner = BoxedGraph(runner, self._device, records.checkpoint)

    def _load_pt(self, model_file: str, head: CheckpointHead = None) -> None:
        """Restore a training checkpoint for eager evaluation."""
        from deepmd.pt_expt.model.checkpoint import (
            restore_checkpoint,
        )

        with kernel_target(self._device):
            selected = restore_checkpoint(load_model_state(model_file), head)
            # The selected branch supplies the runtime interface. The complete
            # training script remains available to show/model-branch.
            self._selected_head = selected.head
            self._model_def_script = selected.script
            self._selected_params = selected.params
            self._init_eager(selected.model)

    def _init_eager(self, source: torch.nn.Module | dict[str, Any]) -> None:
        """Prepare the native graph or extended-coordinate runner for a live model."""
        from deepmd.pt_expt.export.metadata import (
            collect_common_graph_metadata,
        )

        model, lower_kind = self._restore_weights(source)
        self._model = model.to(self._device).eval()
        self._model_output_def = model.model_output_def()
        self.metadata = collect_common_graph_metadata(model, lower_kind=lower_kind)
        # The graph lower returns translated owner outputs. An extended
        # neighbor list returns derivatives for the caller to fold.
        if lower_kind == "graph":
            from deepmd.pt_expt.execution.graph import (
                GraphInputs,
            )

            magnetic = self.metadata["is_spin"]
            width = len(GraphInputs.program_fields(magnetic=magnetic))
            topology_names = self.metadata.get("topologies", ())
            reads_global = self.metadata.get("graph_reads_n_global", False)
            topology_slice = slice(width, -1 if reads_global else None)

            @kernel_target(self._device)
            def _eager_runner_graph(
                *values: torch.Tensor | None,
                request: frozenset[str] | None = None,
                do_atomic_virial: bool = False,
            ) -> dict[str, torch.Tensor]:
                graph = GraphInputs.from_tensor_args(values[:width], magnetic=magnetic)
                return graph.evaluate(
                    model,
                    unflatten_topologies(topology_names, values[topology_slice]),
                    destination_sorted=True,
                    do_atomic_virial=do_atomic_virial,
                    request=request,
                    n_global=values[-1] if reads_global else None,
                )

            self.exported_module = _eager_runner_graph
            return

        @kernel_target(self._device)
        def _eager_runner_nlist(
            ext_coord: torch.Tensor,
            ext_atype: torch.Tensor,
            *values: torch.Tensor | None,
            do_atomic_virial: bool = False,
        ) -> dict[str, torch.Tensor]:
            # The optional extended spin precedes the neighbor list and
            # mapping. All dense programs end with the same condition slots.
            *geometry, fparam, aparam, charge_spin = values
            return model.forward_common_lower(
                ext_coord.detach().requires_grad_(True),
                ext_atype,
                *geometry,
                fparam=fparam,
                aparam=aparam,
                charge_spin=charge_spin,
                do_atomic_virial=do_atomic_virial,
            )

        self.exported_module = _eager_runner_nlist
