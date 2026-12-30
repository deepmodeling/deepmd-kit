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
from deepmd.execution.policy import (
    infer_compile_enabled,
)
from deepmd.export import (
    serialization,
)
from deepmd.export.archive import (
    ArchiveRecords,
    decode_model_record,
    deserialize_export_weights,
    load_pte,
    place_program,
    read_archive,
)
from deepmd.infer.charge_state import (
    ChargeStateFold,
)
from deepmd.infer.deep_eval import (
    ModelEvaluator,
)
from deepmd.kernels.utils import (
    backend_device,
    kernel_target,
)
from deepmd.model.graph_lower import (
    model_supports_embedding,
)
from deepmd.model.records import (
    load_model_state,
)

if TYPE_CHECKING:
    from torch._inductor.package import (
        AOTICompiledModel,
    )

    from deepmd.dpmodel.neighbor.graph.topology import (
        Topology,
    )
    from deepmd.execution.graph import (
        GraphInputs,
    )
    from deepmd.execution.model import (
        ModelExecutor,
    )


@dataclass(frozen=True)
class GraphFreezer:
    """The selected head's portable weights before target-specific compression."""

    device: torch.device
    record: dict[str, Any]
    compress: bool

    def __call__(self, output: str) -> list[str]:
        from deepmd.export.compress import (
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


@dataclass
class LiveGraph:
    """Evaluate named graph inputs with the selected head's live weights."""

    model: torch.nn.Module
    device: torch.device
    compile_eval: bool

    @cached_property
    def executor(self) -> "ModelExecutor | None":
        """Share compiled predictions and derivative traces within this session."""
        if not self.compile_eval:
            return None
        from deepmd.execution.compat import (
            check_compile_torch_version,
        )
        from deepmd.execution.model import (
            ModelExecutor,
        )

        check_compile_torch_version()
        return ModelExecutor(self.model, compile_eval=True)

    def __call__(
        self,
        inputs: "GraphInputs",
        topologies: dict[str, "Topology"],
        n_global: torch.Tensor | None,
        *,
        request: frozenset[str],
        do_atomic_virial: bool,
    ) -> dict[str, torch.Tensor]:
        # Python coordinates enter a bounded search in double precision,
        # independently of the working precision of the selected endpoints.
        graph = inputs.graph
        input_precision = (
            torch.float64
            if graph.selection is not None or graph.coord is not None
            else None
        )
        with kernel_target(self.device):
            return inputs.evaluate(
                self.model,
                topologies,
                executor=self.executor,
                do_atomic_virial=do_atomic_virial,
                request=request,
                n_global=n_global,
                input_precision=input_precision,
            )


class BoxedGraph:
    """Resolve a flat tensor input and named output schema once per package."""

    def __init__(
        self,
        package: "AOTICompiledModel",
        device: torch.device,
        output_keys: tuple[str, ...],
        checkpoint: bytes | None = None,
    ) -> None:
        self._checkpoint = checkpoint
        self.device = device
        self.loader = package.loader
        self.output_keys = output_keys

    def __call__(self, *args: torch.Tensor | None) -> dict[str, torch.Tensor]:
        # boxed_run steals the list. The persistent inputs keep their owners.
        out = self.loader.boxed_run([x for x in args if x is not None])
        return dict(zip(self.output_keys, out, strict=True))

    @cached_property
    def checkpoint(self) -> "BoxedGraph":
        """Load the lower-memory program on the first frame that needs it."""
        if self._checkpoint is None:
            raise RuntimeError("The graph has no checkpointed program")
        runner = _load_package(self._checkpoint, self.device)
        self._checkpoint = None
        return BoxedGraph(runner, self.device, self.output_keys)


class LoadedModel(ModelEvaluator):
    """Load frozen archives and training checkpoints with a common lower interface."""

    @property
    def runner(self) -> Callable[..., dict[str, torch.Tensor]]:
        """Return the lower callable of the loaded package or live model."""
        return self._pt2_runner if self._is_pt2 else self.exported_module

    @cached_property
    def eager(self) -> bool:
        """Live models compute derivatives through autograd during evaluation."""
        return self.model_path is None or self.model_path.endswith(".pt")

    def eager_record(self) -> dict[str, Any]:
        """Snapshot the selected head for export or reconstruction on another device."""
        with kernel_target(self._device):
            record = serialization.serialize_model(self._model, self._selected_params)
        # Applying a deployment limit can change the descriptor's default
        # without changing the source network's feature interface.
        record["supports_embedding"] = self._supports_embedding
        return record

    def graph_freezer(self, freeze_requested: bool) -> GraphFreezer | None:
        """Bind a single-domain export without retaining the eager evaluator."""
        from deepmd.export.compress import (
            can_auto_compress,
        )
        from deepmd.model.graph_lower import (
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
        self._model_json: bytes | str = ""
        self._model: torch.nn.Module | None = None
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
            from deepmd.kernels.utils import (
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

        self._sel = list(self.metadata["sel"])
        self._mixed_types = bool(self.metadata["mixed_types"])
        if self.metadata.get("spin_scheme") == "deepspin":
            self._virtual_scale = torch.as_tensor(
                self.metadata["virtual_scale"], dtype=torch.float64, device=self._device
            )

    def _restore_weights(
        self, source: torch.nn.Module | dict[str, Any]
    ) -> torch.nn.Module:
        """Bind the deployment neighborhood independently of feature support."""
        if isinstance(source, torch.nn.Module):
            # A frozen wrapper delegates predictions to the inner model, which
            # owns the graph interface and the recorded neighborhood.
            model = graph_model(source)
            self._supports_embedding = model_supports_embedding(model)
            # A checkpoint is restored specifically for this session. A caller's
            # module can continue training or move devices independently. Copy it
            # under ordinary tensor semantics so force gradients can save inputs.
            if self.model_path is None:
                model = deepcopy(model)
            return model

        model = deserialize_export_weights(source)
        support = model_supports_embedding(model)
        if support and source.get("auxiliary_tables"):
            # Both the stored tables and the evaluated network must expose
            # features, regardless of the program's neighborhood.
            stored = deserialize_export_weights({"model": source["model"]})
            support = model_supports_embedding(stored)
        self._supports_embedding = support
        serialization.bind_eager_state(model, source)
        return graph_model(model)

    @property
    def _dpmodel(self) -> torch.nn.Module | None:
        """Materialize portable weights only for operations that require them."""
        if self._model is None and self._model_json:
            record = decode_model_record(self._model_json, self.metadata)
            with kernel_target(self._device):
                model = self._restore_weights(record)
                self._model = model.to(self._device).eval()
        return self._model

    def _init_archive(self, records: ArchiveRecords) -> None:
        """Bind the frozen interface without materializing its model weights."""
        self.metadata = records.metadata
        self._model_def_script = records.model_def_script or {}
        # The portable record remains independent of live charge tables
        # and of any replacement of the file at its original path.
        self._model_json = records.model_json
        self._model_output_def = records.output_def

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
        target = records.metadata.get("program_layout", {}).get("device")
        if target not in ("cpu", "cuda"):
            raise ValueError(
                f"Expected a CPU or CUDA deployment target for {model_file!r}, "
                f"got {target!r}. Re-freeze the model with the current DeePMD-kit."
            )
        if target == "cpu":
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
        self._pt2_runner = BoxedGraph(
            runner,
            self._device,
            tuple(self.metadata["output_keys"]),
            records.checkpoint,
        )

    def _load_pt(self, model_file: str, head: CheckpointHead = None) -> None:
        """Restore a training checkpoint for eager evaluation."""
        from deepmd.model.checkpoint import (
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
        """Bind the selected model to the graph program's tensor schema."""
        from deepmd.export.metadata import (
            collect_common_graph_metadata,
        )

        model = self._restore_weights(source).to(self._device).eval()
        self._model = model
        self._model_output_def = model.model_output_def()
        self.metadata = collect_common_graph_metadata(model, lower_kind="graph")
        self.exported_module = LiveGraph(model, self._device, infer_compile_enabled())
