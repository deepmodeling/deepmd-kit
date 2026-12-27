# SPDX-License-Identifier: LGPL-3.0-or-later
"""Model loading and lazy access to exportable PyTorch weights."""

import io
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
from deepmd.pt_expt.export import (
    serialization,
)
from deepmd.pt_expt.export.archive import (
    LOWER_INPUT_KINDS,
    ArchiveRecords,
    decode_model_record,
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
        return record

    def graph_freezer(self, freeze_requested: bool) -> GraphFreezer | None:
        """Bind a single-domain export without retaining the eager evaluator."""
        from deepmd.pt_expt.export.compress import (
            can_auto_compress,
        )
        from deepmd.pt_expt.model.graph_lower import (
            model_exports_graph_lower,
        )

        if self.metadata[
            "lower_input_kind"
        ] != "graph" or not model_exports_graph_lower(self._model):
            return None
        if not freeze_requested:
            return GraphFreezer(self._device, {}, False)
        with kernel_target(self._device):
            automatic = can_auto_compress(self._model)
        return GraphFreezer(self._device, self.eager_record(), automatic)

    def _load_model(
        self,
        model_file: str | torch.nn.Module | dict,
        head: str | int | None,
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
            # A caller's live module can be borrowed only in evaluation mode
            # on this device. Force derivatives cannot save inference tensors.
            if isinstance(model_file, torch.nn.Module) and (
                model_file.training
                or any(
                    t.is_inference() or t.device != self._device
                    for t in chain(model_file.parameters(), model_file.buffers())
                )
            ):
                model_file = serialization.serialize_model(model_file, {})
            with kernel_target(self._device):
                if isinstance(model_file, dict):
                    model = serialization.deserialize_model(model_file)
                    self._model_def_script = deepcopy(
                        model_file.get("model_def_script") or {}
                    )
                    requested = model_file.get("lower_input_kind")
                else:
                    model = model_file
                    self._model_def_script = {}
                    requested = None
                self._selected_params = self._model_def_script
                self._init_eager(model, requested)
        elif self._is_pt2 or model_file.endswith(".pte"):
            from deepmd.config.branches import (
                resolve_checkpoint_head,
            )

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
                f"Unsupported model file '{model_file}' for the pt_expt "
                "backend: expected `.pt2` / `.pte` (deployable archives) or "
                "`.pt` (training checkpoint)."
            )

        self._is_spin = bool(self.metadata["is_spin"])
        self._rcut = float(self.metadata["rcut"])
        self._type_map = list(self.metadata["type_map"])
        self._sel = list(self.metadata["sel"])
        self._mixed_types = bool(self.metadata["mixed_types"])
        if self._is_spin and self.metadata["lower_input_kind"] == "nlist":
            self._virtual_scale = torch.as_tensor(
                self.metadata["virtual_scale"], dtype=torch.float64, device=self._device
            )
        # The dense lower returns internal names. Graph programs expose
        # public predictions and use the same definitions as eager models.
        if self.metadata["lower_input_kind"] in ("graph", CANONICAL_LOWER_KIND):
            self.graph_outputs = self._model_output_def.translated(
                self.metadata["output_kind"]
            )
            self._OUTDEF_DP2BACKEND = {
                field.name: key for key, field in self.graph_outputs.items()
            }

    @property
    def _dpmodel(self) -> torch.nn.Module | None:
        """Materialize portable weights only for operations that require them."""
        if self._model is None and self._model_json:
            record = decode_model_record(self._model_json)
            with kernel_target(self._device):
                model = serialization.deserialize_model(record)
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

        # A virtual-site program can store the displacement scales solely
        # in its construction parameters or its portable spin record.
        if (
            self.metadata["is_spin"]
            and self.metadata["lower_input_kind"] == "nlist"
            and "virtual_scale" not in self.metadata
        ):
            from deepmd.dpmodel.spin import (
                Spin,
            )

            scale = (self._model_def_script.get("spin") or {}).get("virtual_scale")
            if scale is None and self._model_json:
                record = decode_model_record(self._model_json)
                scale = record["model"]["spin"]["virtual_scale"]
            if scale is None:
                raise ValueError(
                    "Virtual-spin neighbor selection requires virtual_scale in "
                    "the archive metadata, model definition or portable weights."
                )
            spin = Spin(use_spin=self.metadata["use_spin"], virtual_scale=scale)
            self.metadata["virtual_scale"] = spin.get_virtual_scale_mask().tolist()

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

    def _load_pt(self, model_file: str, head: str | int | None = None) -> None:
        """Restore a training checkpoint for eager evaluation."""
        from deepmd.pt_expt.model.checkpoint import (
            restore_checkpoint,
        )

        with kernel_target(self._device):
            selected = restore_checkpoint(self._take_checkpoint(model_file), head)
            # The selected branch supplies the runtime interface. The complete
            # training script remains available to show/model-branch.
            self._selected_head = selected.head
            self._model_def_script = selected.script
            self._selected_params = selected.params
            self._init_eager(selected.model)

    def _init_eager(self, model: torch.nn.Module, requested: str | None = None) -> None:
        """Prepare the native graph or extended-coordinate runner for a live model."""
        model = model.to(self._device).eval()

        from deepmd.pt_expt.export.metadata import (
            collect_common_graph_metadata,
        )
        from deepmd.pt_expt.model.graph_lower import (
            model_uses_graph_lower,
        )

        if requested not in (None, "auto") and requested not in LOWER_INPUT_KINDS:
            raise ValueError(f"Unsupported lower_input_kind {requested!r}.")
        # Portable records retain the neighborhood semantics. Both graph
        # layouts use the ordinary graph interface for eager evaluation.
        use_graph_lower = requested != "nlist" and model_uses_graph_lower(model)
        if requested in ("graph", CANONICAL_LOWER_KIND) and not use_graph_lower:
            raise ValueError(f"{type(model).__name__} has no eager graph interface.")
        if not use_graph_lower and model.atomic_model.requires_full_neighbor_list():
            raise ValueError(
                f"{type(model).__name__} requires all neighbors within the cutoff "
                "and cannot be evaluated through the dense lower."
            )
        lower_kind = "graph" if use_graph_lower else "nlist"
        self._model = model
        self._model_output_def = model.model_output_def()
        self.metadata = collect_common_graph_metadata(model, lower_kind=lower_kind)
        # The graph lower returns translated owner outputs. An extended
        # neighbor list returns derivatives for the caller to fold.
        if use_graph_lower:
            from deepmd.pt_expt.execution.graph import (
                GraphInputs,
            )

            fields = GraphInputs.program_fields(magnetic=self.metadata["is_spin"])
            topology_names = self.metadata.get("topologies", ())
            reads_global = self.metadata.get("graph_reads_n_global", False)
            topology_slice = slice(len(fields), -1 if reads_global else None)

            @kernel_target(self._device)
            def _eager_runner_graph(
                *values: torch.Tensor | None,
                request: frozenset[str] | None = None,
                do_atomic_virial: bool = False,
            ) -> dict[str, torch.Tensor]:
                graph = GraphInputs(
                    **dict(zip(fields, values[: len(fields)], strict=True))
                )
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
