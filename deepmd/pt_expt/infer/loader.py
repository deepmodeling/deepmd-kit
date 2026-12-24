# SPDX-License-Identifier: LGPL-3.0-or-later
"""Model loading and lazy access to exportable PyTorch weights."""

import json
from collections.abc import (
    Callable,
    Iterator,
)
from contextlib import (
    contextmanager,
    nullcontext,
)
from copy import (
    deepcopy,
)
from functools import (
    cached_property,
    partial,
)
from threading import (
    Lock,
)
from typing import (
    Any,
)

import torch

from deepmd.dpmodel.output_def import (
    FittingOutputDef,
    ModelOutputDef,
    OutputVariableCategory,
    OutputVariableDef,
)
from deepmd.dpmodel.utils.neighbor_graph import (
    unflatten_topologies,
)
from deepmd.infer.deep_eval import (
    FeatureEvaluator,
)
from deepmd.pt_expt.infer.charge_state import (
    ChargeStateFold,
)
from deepmd.pt_expt.utils.canonical_graph import (
    CANONICAL_LOWER_KIND,
)
from deepmd.utils.charge_state import (
    CHARGE_STATE_TABLE_RANGES,
)
from deepmd.utils.pt_checkpoint import (
    detect_pt_checkpoint_backend,
)

_export_lock = Lock()


@contextmanager
def _export_target(device: torch.device) -> Iterator[None]:
    """Keep the selected backend device through CPU tracing and packaging."""
    from deepmd.pt_expt.utils import (
        env,
    )

    with (
        _export_lock,
        torch.cuda.device(device) if device.type == "cuda" else nullcontext(),
    ):
        previous = env.DEVICE
        env.DEVICE = device
        try:
            yield
        finally:
            env.DEVICE = previous


def _export_graph(
    source: str | torch.nn.Module,
    output: str,
    *,
    device: torch.device,
    head: str | None,
    compress: bool,
) -> None:
    """Export a training checkpoint or a snapshot of live weights without modifying them."""
    from deepmd.pt_expt.entrypoints.compress import (
        compress_model,
    )
    from deepmd.pt_expt.entrypoints.main import (
        freeze,
    )
    from deepmd.pt_expt.model.model import (
        BaseModel,
    )
    from deepmd.pt_expt.utils.serialization import (
        deserialize_to_file,
    )

    with _export_target(device):
        if isinstance(source, str):
            freeze(
                source,
                output,
                head=head,
                lower_kind="graph",
                with_comm=False,
                compress=compress,
            )
        elif compress:
            compress_model(
                BaseModel.deserialize(source.serialize()), output, with_comm=False
            )
        else:
            deserialize_to_file(
                output,
                {"model": source.serialize()},
                lower_kind="auto",
                with_comm=False,
                do_atomic_virial=True,
            )


class BoxedGraph:
    """Resolve a flat tensor input and named output schema once per package."""

    def __init__(
        self, package: Any, device: torch.device, checkpoint: bytes | None = None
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
        import io

        from torch._inductor import (
            aoti_load_package,
        )

        if self._checkpoint is None:
            raise RuntimeError("The graph has no checkpointed program")
        runner = aoti_load_package(
            io.BytesIO(self._checkpoint),
            run_single_threaded=True,
            device_index=self.device.index if self.device.index is not None else -1,
        )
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

    def graph_freezer(self, compress: bool) -> Callable[..., None] | None:
        """Bind a single-domain export without retaining the eager evaluator."""
        if self.metadata["lower_input_kind"] != "graph":
            return None
        from deepmd.pt_expt.entrypoints.compress import (
            can_auto_compress,
        )

        with _export_target(self._device):
            automatic = compress and can_auto_compress(self._dpmodel)
        return partial(
            _export_graph,
            device=self._device,
            head=self._selected_head,
            compress=automatic,
        )

    def _load_model(
        self,
        model_file: str | torch.nn.Module,
        head: str | int | None,
        device: str | torch.device | None = None,
    ) -> None:
        from deepmd.pt_expt.utils.env import (
            DEVICE,
        )

        self.model_path = model_file if isinstance(model_file, str) else None
        self._device = torch.device(device) if device is not None else DEVICE
        if self._device.type == "cuda" and self._device.index is None:
            self._device = torch.device("cuda", torch.cuda.current_device())
        self._is_pt2 = isinstance(model_file, str) and model_file.endswith(".pt2")
        # Only a compressed ``.pt2`` folds its charge state into constants; a
        # model that reads the condition as an ordinary input needs no rebuild.
        self._charge_state_fold: ChargeStateFold | None = None
        self._dpmodel_charge_state: tuple[float, ...] | None = None

        if isinstance(model_file, torch.nn.Module):
            if head is not None:
                raise ValueError("A head can only be selected on a checkpoint")
            self._selected_head = None
            self._init_eager(model_file, {})
        elif self._is_pt2:
            self._load_pt2(model_file)
        elif model_file.endswith(".pte"):
            self._load_pte(model_file)
        elif model_file.endswith(".pt"):
            self._load_pt(model_file, head=head)
        else:
            raise ValueError(
                f"Unsupported model file '{model_file}' for the pt_expt "
                "backend: expected `.pt2` / `.pte` (deployable archives) or "
                "`.pt` (training checkpoint)."
            )

    @property
    def _dpmodel(self) -> torch.nn.Module | None:
        """Materialize optional weights only when a caller needs the model."""
        if self._model is None and self._model_json:
            self._init_from_model_json(self._model_json)
            self._model_json = ""
        return self._model

    @_dpmodel.setter
    def _dpmodel(self, model: torch.nn.Module | None) -> None:
        self._model = model

    def _init_archive(self, model_json: str | bytes) -> None:
        """Prefer the frozen ABI for energy models with complete metadata."""
        defs = self.metadata.get("fitting_output_defs", ())
        if model_json and not any(d["name"] == "energy" for d in defs):
            self._init_from_model_json(model_json)
        else:
            self._init_from_metadata()
            self._model_json = model_json

    @staticmethod
    def _model_data(model_json: str | bytes) -> dict[str, Any]:
        """Decode the serialized model without allocating device weights."""
        from deepmd.pt_expt.utils.serialization import (
            _json_to_numpy,
        )

        return _json_to_numpy(json.loads(model_json))["model"]

    def _init_from_model_json(self, model_json_str: str | bytes) -> None:
        """Deserialize model.json and derive model API from the dpmodel instance.

        The deserialized model is placed on the device of the evaluator, which
        a ``.pt2`` loader resolves from its package before calling this.
        """
        from deepmd.pt_expt.model.model import (
            BaseModel,
        )

        model_data = self._model_data(model_json_str)
        model_type = model_data.get("type")
        if model_type == "spin_ener":
            from deepmd.pt_expt.model.spin_model import (
                SpinModel,
            )

            self._dpmodel = SpinModel.deserialize(model_data)
            self._is_spin = True
        else:
            # Registry-dispatched: wrapper classes registered in the pt_expt
            # BaseModel registry (e.g. the native-spin models, type
            # "native_spin") come back as their pt_expt torch classes and
            # declare spin via the base-model capability method.
            self._dpmodel = BaseModel.deserialize(model_data)
            self._is_spin = self._dpmodel.has_spin()
        self._dpmodel.to(self._device).eval()

        self._rcut = self._dpmodel.get_rcut()
        self._type_map = self._dpmodel.get_type_map()
        self._sel = list(self._dpmodel.get_sel())
        self._mixed_types = bool(self._dpmodel.mixed_types())
        if self._is_spin:
            spin_fitting_defs = self._dpmodel.model_output_def().def_outp.get_data()
            # Keep only physical fitting outputs; mask is derived by ModelOutputDef.
            fitting_defs = [
                vdef for name, vdef in spin_fitting_defs.items() if name != "mask"
            ]
            self._model_output_def = ModelOutputDef(FittingOutputDef(fitting_defs))
        else:
            self._model_output_def = ModelOutputDef(self._dpmodel.atomic_output_def())

    def _init_from_metadata(self) -> None:
        """Initialize DeepEval from ``metadata.json`` alone.

        Used when the ``.pt2`` / ``.pte`` archive ships no ``model.json``
        (e.g. for backends that do not travel through the dpmodel round-trip).
        The metadata contract is the same one the C++ ``DeepPotPTExpt``
        reader consumes, so anything that validates against the C++ side
        automatically validates here.

        ``self._dpmodel`` is left as ``None`` to signal the metadata-only
        mode.  Inference does not need it: it runs through
        ``aoti_load_package`` / the exported module and uses plain
        attributes (``self._rcut``, ``self._sel``, ``self._mixed_types``,
        ``self._model_output_def``) for all metadata-level queries.
        """
        self._dpmodel = None
        self._is_spin = bool(self.metadata.get("is_spin", False))
        self._rcut = float(self.metadata["rcut"])
        self._type_map = list(self.metadata["type_map"])
        self._sel = [int(s) for s in self.metadata["sel"]]
        self._mixed_types = bool(self.metadata["mixed_types"])

        fitting_defs = []
        for vdef in self.metadata["fitting_output_defs"]:
            fitting_defs.append(
                OutputVariableDef(
                    name=vdef["name"],
                    shape=list(vdef["shape"]),
                    reducible=vdef.get("reducible", False),
                    r_differentiable=vdef.get("r_differentiable", False),
                    c_differentiable=vdef.get("c_differentiable", False),
                    atomic=vdef.get("atomic", True),
                    category=int(
                        vdef.get("category", OutputVariableCategory.OUT.value)
                    ),
                    r_hessian=vdef.get("r_hessian", False),
                    magnetic=vdef.get("magnetic", False),
                    intensive=vdef.get("intensive", False),
                )
            )
        self._model_output_def = ModelOutputDef(FittingOutputDef(fitting_defs))

    def _load_pte(self, model_file: str) -> None:
        """Load a .pte (torch.export) model file.

        ``model.json`` is optional: when present it is used to reconstruct
        the dpmodel instance (enabling dpmodel-level introspection such as
        ``eval_descriptor``); when absent we fall back to pure metadata
        mode via :meth:`_init_from_metadata`.  ``metadata.json`` is the
        only contract the inference path actually requires.
        """
        extra_files = {
            "model.json": "",
            "model_def_script.json": "",
            "metadata.json": "",
        }
        # A frozen archive records the custom operators its graph calls, so the
        # schemas must exist before the exported program is deserialized.
        from deepmd.pt_expt.kernels.utils import (
            ensure_exported_kernels,
        )

        ensure_exported_kernels()
        # Archive loading stages raw storages on CPU before restoring their
        # recorded devices, including when the caller selects another default.
        with torch.device("cpu"):
            exported = torch.export.load(model_file, extra_files=extra_files)
        if any(
            t.device != self._device
            for t in exported.state_dict.values()
            if isinstance(t, torch.Tensor)
        ):
            from torch.export.passes import (
                move_to_device_pass,
            )

            exported = move_to_device_pass(exported, self._device)
        self.exported_module = exported.module()
        mds = extra_files["model_def_script.json"]
        self._model_def_script = json.loads(mds) if mds else {}
        md = extra_files["metadata.json"]
        if not md:
            raise ValueError(
                f"Invalid .pte file '{model_file}': missing 'metadata.json'"
            )
        self.metadata = json.loads(md)

        self._init_archive(extra_files["model.json"])

    def _load_pt2(self, model_file: str) -> None:
        """Load a .pt2 (AOTInductor) model file.

        ``model.json`` is optional — it only enables the dpmodel
        round-trip (used by ``eval_descriptor``, ``eval_typeebd``, etc.).
        Pure AOTI inference (``DeepPot.eval`` / ``dp test`` / ASE
        calculator) only needs ``metadata.json``, matching the contract
        the C++ ``DeepPotPTExpt`` reader enforces.

        Archive entries are located under ``model/extra/`` so that the
        PyTorch 2.11 ``load_pt2`` loader accepts the archive without the
        "outdated pt2 file" fallback warning.  A compressed charge-conditioned
        archive carries a second compiled artifact beside the inference lower,
        which :class:`ChargeStateFold` loads to serve a runtime condition.
        """
        import zipfile

        from torch._inductor import (
            aoti_load_package,
        )

        from deepmd.pt_expt.kernels.utils import (
            ensure_exported_kernels,
        )
        from deepmd.pt_expt.utils.serialization import (
            PT2_BINARY_PREFIX,
            PT2_EXTRA_PREFIX,
        )

        ensure_exported_kernels()

        md_entry = PT2_EXTRA_PREFIX + "metadata.json"
        model_json_entry = PT2_EXTRA_PREFIX + "model.json"
        mds_entry = PT2_EXTRA_PREFIX + "model_def_script.json"

        # Read metadata from the .pt2 ZIP archive
        with zipfile.ZipFile(model_file, "r") as zf:
            names = zf.namelist()
            if md_entry not in names:
                raise ValueError(
                    f"Invalid .pt2 file '{model_file}': missing '{md_entry}'"
                )
            self.metadata = json.loads(zf.read(md_entry))
            # Pin both schedules to the same weights even if another process
            # atomically replaces the archive before a large frame arrives.
            checkpoint = None
            if self.metadata.get("canonical_checkpoint"):
                entry = PT2_BINARY_PREFIX + "forward_lower_checkpointed.pt2"
                if entry not in names:
                    raise ValueError(
                        f"Invalid .pt2 file '{model_file}': missing '{entry}'"
                    )
                checkpoint = zf.read(entry)
            model_json_str = ""
            if model_json_entry in names:
                model_json_str = zf.read(model_json_entry)
            mds = ""
            if mds_entry in names:
                mds = zf.read(mds_entry).decode("utf-8")

        # A package runs on the device it was compiled for: a package compiled
        # for the CPU on the CPU whether or not a CUDA device is visible. The
        # deserialized model below follows it.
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

        self._model_def_script = json.loads(mds) if mds else {}
        self._init_archive(model_json_str)
        runner = aoti_load_package(
            model_file,
            run_single_threaded=True,
            device_index=self._device.index if self._device.index is not None else -1,
        )
        self.exported_module = None
        self._charge_state_fold = ChargeStateFold.load(
            model_file, self.metadata, runner, self._device
        )
        self._pt2_runner = runner
        if self.metadata.get("lower_input_kind") in ("graph", CANONICAL_LOWER_KIND):
            self._pt2_runner = BoxedGraph(runner, self._device, checkpoint)

    def _load_pt(self, model_file: str, head: str | int | None = None) -> None:
        """Load a `.pt` training checkpoint (eager mode, no torch.export)."""
        from deepmd.pt_expt.entrypoints.main import (
            load_checkpoint_model,
        )

        checkpoint = torch.load(
            model_file, map_location=self._device, weights_only=True
        )
        checkpoint_backend = detect_pt_checkpoint_backend(checkpoint)
        state_dict = checkpoint
        if isinstance(state_dict, dict) and "model" in state_dict:
            state_dict = state_dict["model"]
        if checkpoint_backend == "pt":
            raise ValueError(
                f"Checkpoint '{model_file}' uses the regular `pt` parameter "
                "dialect. Load it with `dp --pt`, or export it to `.pt2` / "
                "`.pte` before loading it with `pt_expt`."
            )
        if checkpoint_backend is None:
            raise ValueError(
                f"Cannot determine the parameter dialect of checkpoint "
                f"'{model_file}': its state dictionary is ambiguous or does "
                "not contain backend-specific parameter names. Load it with "
                "the backend that produced it, or use an unambiguous "
                "pt_expt training checkpoint."
            )
        extra = state_dict.get("_extra_state") if isinstance(state_dict, dict) else None
        if not (isinstance(extra, dict) and "model_params" in extra):
            raise ValueError(
                f"Invalid .pt file '{model_file}': expected a pt_expt training "
                "checkpoint containing '_extra_state' with nested "
                "'model_params'. If this is a legacy pt-trained checkpoint, "
                "load it with `dp --pt` instead. If this is an exported model, "
                "use a `.pte` or `.pt2` artifact."
            )

        # Strip the `_CompiledModel` wrapper that pt_expt training applies
        # after compilation.  The saved state_dict has
        # `model.Default.original_model.X` keys (the real weights).  Some
        # checkpoints additionally carry
        # `model.Default.compiled_forward_lower._orig_mod._param_constant*`
        # / `_tensor_constant*` keys (graph constants baked into a compiled
        # forward — duplicates of the real weights, useless for eager
        # inference).  Drop the latter and unwrap the former.
        cleaned: dict[str, Any] = {}
        compiled_marker = ".compiled_forward_lower."
        # Per-task buffer copies registered on _CompiledModel (bias_atom_e,
        # case_embd) — real values live on the original model's fitting net.
        task_buf_marker = "._task_"
        wrapper_infix = ".original_model."
        for key, value in state_dict.items():
            if compiled_marker in key:
                continue
            if task_buf_marker in key:
                continue
            if wrapper_infix in key:
                key = key.replace(wrapper_infix, ".", 1)
            cleaned[key] = value
        state_dict = cleaned

        from deepmd.utils.model_branch_dict import (
            get_model_dict,
        )

        params = extra["model_params"]
        if "model_dict" in params:
            # Multi-task: pick the requested task (defaults to "Default" if present).
            heads = list(params["model_dict"].keys())
            aliases, _ = get_model_dict(params["model_dict"])
            # Match the regular PT loader: show passes an integer sentinel
            # to load the first branch while inspecting all model metadata.
            if isinstance(head, int):
                head = heads[0]
            if head is None:
                if "Default" in aliases:
                    head = "Default"
                else:
                    raise ValueError(
                        f"Multi-task checkpoint '{model_file}' has tasks "
                        f"{heads}; pass --task to select one."
                    )
            if head not in aliases:
                head = next(
                    (name for name in aliases if name.lower() == head.lower()), head
                )
            if head not in aliases:
                raise ValueError(
                    f"Task '{head}' not found in checkpoint '{model_file}'. "
                    f"Available tasks: {heads}; aliases: {list(aliases)}."
                )
            head = aliases[head]

        else:
            # Single-task checkpoints have no branch to select or export.
            head = None

        model, _ = load_checkpoint_model(state_dict, head)
        # Preserve the canonical branch actually loaded for downstream exporters.
        self._selected_head = head
        self._init_eager(model, params)

    def _init_eager(self, model: torch.nn.Module, params: dict[str, Any]) -> None:
        """Prepare the native graph or extended-coordinate runner for a live model."""
        model = model.to(self._device).eval()

        from deepmd.pt_expt.model.graph_lower import (
            model_uses_graph_lower,
        )

        use_graph_lower = model_uses_graph_lower(model)
        topology_names = model.atomic_model.required_topologies()
        self._dpmodel = model
        self._is_spin = bool(model.has_spin())
        self._rcut = model.get_rcut()
        self._type_map = model.get_type_map()
        self._sel = list(model.get_sel())
        self._mixed_types = bool(model.mixed_types())
        if self._is_spin:
            self._model_output_def = ModelOutputDef(
                FittingOutputDef(
                    [
                        OutputVariableDef(
                            "energy",
                            shape=[1],
                            reducible=True,
                            r_differentiable=True,
                            c_differentiable=True,
                            atomic=True,
                            magnetic=True,
                        )
                    ]
                )
            )
        else:
            self._model_output_def = ModelOutputDef(model.atomic_output_def())
        # Keep every branch for show/model-branch; inference still uses only
        # the selected model and its branch-specific metadata below.
        self._model_def_script = deepcopy(params)
        # Populate metadata so eval helpers (e.g. default_fparam fallback)
        # behave the same as the .pt2/.pte path.  Mirrors the fields that
        # `_collect_metadata` writes into metadata.json.
        self.metadata = {
            "type_map": model.get_type_map(),
            # via the model API, not the descriptor: compositions
            # (LinearEnergyAtomicModel) have no single descriptor to reach for
            "ntypes": len(model.get_type_map()),
            "rcut": model.get_rcut(),
            "sel": model.get_sel(),
            "dim_fparam": model.get_dim_fparam(),
            "dim_aparam": model.get_dim_aparam(),
            "dim_chg_spin": model.get_dim_chg_spin(),
            "mixed_types": model.mixed_types(),
            "has_default_fparam": model.has_default_fparam(),
            "default_fparam": model.get_default_fparam(),
            "has_chg_spin_ebd": model.has_chg_spin_ebd(),
            "has_default_chg_spin": model.get_default_chg_spin() is not None,
            "default_chg_spin": model.get_default_chg_spin(),
            "chg_spin_table_ranges": (
                [list(bounds) for bounds in CHARGE_STATE_TABLE_RANGES]
                if model.has_chg_spin_ebd()
                else None
            ),
            "is_spin": self._is_spin,
            "lower_input_kind": "graph" if use_graph_lower else "nlist",
        }
        if topology_names:
            self.metadata["topologies"] = list(topology_names)
            self.metadata["topology_params"] = model.atomic_model.topology_params()
        if use_graph_lower:
            from deepmd.pt_expt.model.graph_lower import (
                graph_edge_dtype,
            )

            self.metadata["graph_edge_dtype"] = graph_edge_dtype(model, "graph")
        if self._is_spin:
            self.metadata["ntypes_spin"] = model.spin.get_ntypes_spin()
            self.metadata["use_spin"] = [bool(v) for v in model.spin.use_spin]

        # Eager runners use the same ABI as the corresponding exported lower.
        # Graph-eligible checkpoints preserve the source model's default
        # graph-forward semantics; all other checkpoints use the dense lower.
        # The dense runner emits internal keys consumed by
        # ``communicate_extended_output``, while the graph runner emits local
        # public keys consumed directly by ``_eval_model_graph``.
        #
        # Graph:      (..., source_row_ptr, fparam, aparam, charge_spin,
        #              *topology inputs)
        # Graph spin: (..., source_row_ptr, spin, fparam, aparam, charge_spin)
        # Nlist:      (ext_coord, ext_atype, nlist, mapping, fparam, aparam)
        # Nlist spin: (ext_coord, ext_atype, ext_spin, nlist, mapping, fparam, aparam)
        if use_graph_lower:
            if self._is_spin:

                def _eager_runner_graph_spin(
                    atype: torch.Tensor,
                    n_node: torch.Tensor,
                    n_local: torch.Tensor,
                    edge_index: torch.Tensor,
                    edge_vec: torch.Tensor,
                    edge_mask: torch.Tensor,
                    destination_order: torch.Tensor,
                    destination_row_ptr: torch.Tensor,
                    source_order: torch.Tensor,
                    source_row_ptr: torch.Tensor,
                    spin: torch.Tensor,
                    fparam: torch.Tensor | None,
                    aparam: torch.Tensor | None,
                    charge_spin: torch.Tensor | None = None,
                ) -> dict[str, torch.Tensor]:
                    model_ret = model.forward_common_lower_graph(
                        atype,
                        n_node,
                        n_local,
                        edge_index,
                        edge_vec,
                        edge_mask,
                        destination_order,
                        destination_row_ptr,
                        source_order,
                        source_row_ptr,
                        destination_sorted=True,
                        do_atomic_virial=True,
                        fparam=fparam,
                        aparam=aparam,
                        charge_spin=charge_spin,
                        spin=spin,
                    )
                    return model._translate_eager_call(
                        model_ret,
                        atype,
                        do_atomic_virial=True,
                    )

                self.exported_module = _eager_runner_graph_spin
            else:
                from deepmd.pt_expt.model.ener_model import (
                    _translate_energy_keys,
                )

                do_grad_r = model.do_grad_r("energy")
                do_grad_c = model.do_grad_c("energy")

                def _eager_runner_graph(
                    atype: torch.Tensor,
                    n_node: torch.Tensor,
                    n_local: torch.Tensor,
                    edge_index: torch.Tensor,
                    edge_vec: torch.Tensor,
                    edge_mask: torch.Tensor,
                    destination_order: torch.Tensor,
                    destination_row_ptr: torch.Tensor,
                    source_order: torch.Tensor,
                    source_row_ptr: torch.Tensor,
                    fparam: torch.Tensor | None,
                    aparam: torch.Tensor | None,
                    charge_spin: torch.Tensor | None = None,
                    *topology_vals: torch.Tensor,
                ) -> dict[str, torch.Tensor]:
                    model_ret = model.forward_common_lower_graph(
                        atype,
                        n_node,
                        n_local,
                        edge_index,
                        edge_vec,
                        edge_mask,
                        destination_order,
                        destination_row_ptr,
                        source_order,
                        source_row_ptr,
                        destination_sorted=True,
                        do_atomic_virial=True,
                        fparam=fparam,
                        aparam=aparam,
                        charge_spin=charge_spin,
                        topologies=unflatten_topologies(topology_names, topology_vals),
                    )
                    return _translate_energy_keys(
                        model_ret,
                        do_grad_r=do_grad_r,
                        do_grad_c=do_grad_c,
                        do_atomic_virial=True,
                        local=True,
                    )

                self.exported_module = _eager_runner_graph
        else:
            if self._is_spin:

                def _eager_runner_spin(
                    ext_coord: torch.Tensor,
                    ext_atype: torch.Tensor,
                    ext_spin: torch.Tensor,
                    nlist: torch.Tensor,
                    mapping: torch.Tensor | None,
                    fparam: torch.Tensor | None,
                    aparam: torch.Tensor | None,
                    charge_spin: torch.Tensor | None = None,
                ) -> dict[str, torch.Tensor]:
                    ext_coord = ext_coord.detach().requires_grad_(True)
                    return model.forward_common_lower(
                        ext_coord,
                        ext_atype,
                        ext_spin,
                        nlist,
                        mapping,
                        fparam=fparam,
                        aparam=aparam,
                        charge_spin=charge_spin,
                        do_atomic_virial=True,
                    )

                self.exported_module = _eager_runner_spin
            else:

                def _eager_runner(
                    ext_coord: torch.Tensor,
                    ext_atype: torch.Tensor,
                    nlist: torch.Tensor,
                    mapping: torch.Tensor | None,
                    fparam: torch.Tensor | None,
                    aparam: torch.Tensor | None,
                    charge_spin: torch.Tensor | None = None,
                ) -> dict[str, torch.Tensor]:
                    ext_coord = ext_coord.detach().requires_grad_(True)
                    return model.forward_common_lower(
                        ext_coord,
                        ext_atype,
                        nlist,
                        mapping,
                        fparam=fparam,
                        aparam=aparam,
                        charge_spin=charge_spin,
                        do_atomic_virial=True,
                    )

                self.exported_module = _eager_runner
