# SPDX-License-Identifier: LGPL-3.0-or-later
import json
import warnings
from collections.abc import (
    Callable,
)
from copy import (
    deepcopy,
)
from typing import (
    TYPE_CHECKING,
    Any,
    Optional,
)

import numpy as np
import torch

from deepmd.dpmodel.model.transform_output import (
    communicate_extended_output,
)
from deepmd.dpmodel.output_def import (
    FittingOutputDef,
    ModelOutputDef,
    OutputVariableCategory,
    OutputVariableDef,
)
from deepmd.dpmodel.utils.neighbor_graph import (
    PME_MESH,
    build_topologies,
    check_complete_frames,
    check_periodic_cells,
    flatten_topologies,
    unflatten_topologies,
)
from deepmd.dpmodel.utils.nlist import (
    build_neighbor_list,
    extend_coord_with_ghosts,
    nlist_distinguish_types,
)
from deepmd.dpmodel.utils.region import (
    normalize_coord,
)
from deepmd.env import (
    GLOBAL_NP_FLOAT_PRECISION,
)
from deepmd.infer.deep_dipole import (
    DeepDipole,
)
from deepmd.infer.deep_dos import (
    DeepDOS,
)
from deepmd.infer.deep_eval import DeepEval as DeepEvalWrapper
from deepmd.infer.deep_eval import (
    DeepEvalBackend,
    _standardize_fparam_aparam,
)
from deepmd.infer.deep_polar import (
    DeepPolar,
)
from deepmd.infer.deep_pot import (
    DeepPot,
)
from deepmd.infer.deep_property import (
    DeepProperty,
)
from deepmd.infer.deep_wfc import (
    DeepWFC,
)
from deepmd.pt.utils.auto_batch_size import (
    AutoBatchSize,
)
from deepmd.pt_expt.infer.charge_state import (
    ChargeStateFold,
    charge_states_per_frame,
    single_charge_state,
)
from deepmd.pt_expt.utils.auto_neighbor_list import (
    make_neighbor_list,
)
from deepmd.pt_expt.utils.canonical_graph import (
    CANONICAL_LOWER_KIND,
)
from deepmd.pt_expt.utils.edge_schema import (
    edge_schema_from_extended,
)
from deepmd.pt_expt.utils.vesin_search import (
    VesinNeighborSearch,
)
from deepmd.utils.charge_state import (
    CHARGE_STATE_TABLE_RANGES,
)
from deepmd.utils.pt_checkpoint import (
    detect_pt_checkpoint_backend,
)

if TYPE_CHECKING:
    import ase.neighborlist

    from deepmd.dpmodel.utils.exclude_mask import (
        PairExcludeMask,
    )
    from deepmd.dpmodel.utils.neighbor_graph import (
        NeighborGraph,
    )
    from deepmd.pt_expt.utils.canonical_graph import (
        CanonicalGraph,
    )


# Public output keys emitted by graph-lower forwards, keyed by the
# output-variable category that ``request_defs`` carries. The graph path is
# local-only (``N == sum(n_node)`` nodes, no ghosts), so its outputs are already
# at local-atom resolution and require no ``communicate_extended_output``
# fold-back.
_GRAPH_CATEGORY_TO_KEY = {
    OutputVariableCategory.OUT: "atom_energy",
    OutputVariableCategory.REDU: "energy",
    OutputVariableCategory.DERV_R: "force",
    OutputVariableCategory.DERV_C_REDU: "virial",
    OutputVariableCategory.DERV_C: "atom_virial",
}


def _graph_spin_output_key(odef: "OutputVariableDef") -> str | None:
    """Map a native-spin request def to its graph-spin public model key.

    Twin of ``_GRAPH_CATEGORY_TO_KEY`` for
    ``NativeSpinEnergyModel.forward_lower_graph_exportable``'s output dict
    (``atom_energy``, ``energy``, ``force``, ``force_mag``, ``virial``,
    ``mask_mag``, ``atom_virial``).  Category alone
    is NOT enough here: ``do_derivative`` (``deepmd.dpmodel.output_def``)
    gives the magnetic derivative def (``energy_derv_r_mag``) the SAME
    category as the physical one (``energy_derv_r``) -- only ``.magnetic``
    tells them apart -- so this checks ``magnetic`` before falling back to
    the category table.  ``mask_mag`` is exported directly by the graph
    forward (the model owns the derivation -- see
    ``NativeSpinEnergyModel._spin_active_mask``), so it maps to its own key
    and is read like any other output.  Returns ``None`` only for ``mask``
    (the real-atom mask, a virtual-atom-scheme concept the native-spin
    graph ABI does not produce); that falls back to the NaN-filled
    placeholder, same as any other unavailable output.
    """
    if odef.name == "mask":
        return None
    if odef.name == "mask_mag":
        return "mask_mag"
    if odef.magnetic and odef.category == OutputVariableCategory.DERV_R:
        return "force_mag"
    return _GRAPH_CATEGORY_TO_KEY.get(odef.category)


def _warn_legacy_edge_vec(metadata: dict) -> None:
    """Warn once per model load when an edge_vec-schema artifact is opened.

    The ``edge_vec`` lower schema is produced only by the pt backend's
    SeZM/DPA4 freeze and is superseded by the NeighborGraph lower. Support
    will be removed in a future release; energy SeZM checkpoints can be
    refrozen through the pt_expt backend (graph schema) instead.

    Parameters
    ----------
    metadata
        The ``metadata.json`` dict of the opened ``.pt2`` archive.
    """
    if metadata.get("lower_input_kind") == "edge_vec":
        warnings.warn(
            "This .pt2 uses the deprecated edge_vec lower schema (pt-backend "
            "SeZM/DPA4 freeze). Support will be removed in a future release; "
            "refreeze the checkpoint with the pt_expt backend (graph schema).",
            DeprecationWarning,
            stacklevel=3,
        )


class DeepEval(DeepEvalBackend):
    """PyTorch Exportable backend implementation of DeepEval.

    Loads a .pte or .pt2 file containing a torch.export-ed model and evaluates
    it using pre-built neighbor lists.

    Parameters
    ----------
    model_file : Path
        The name of the .pte or .pt2 model file.
    output_def : ModelOutputDef
        The output definition of the model.
    *args : list
        Positional arguments.
    auto_batch_size : bool or int or AutoBatchSize, default: True
        If True, automatic batch size will be used. If int, it will be used
        as the initial batch size.
    neighbor_list : ase.neighborlist.NewPrimitiveNeighborList, optional
        The ASE neighbor list class for nlist-routed artifacts. If None, the
        neighbor list will be built natively. Explicit neighbor lists are
        rejected for graph-routed artifacts because switching those models to
        the nlist lower can change their predictions. Use
        ``neighbor_graph_method="ase"`` for ASE-based graph construction.
    nlist_backend : str, default: "auto"
        Neighbor-list builder for the NLIST/extended lower path (``.pte``,
        nlist-form ``.pt2``, and dense-routed ``.pt`` checkpoints):
        ``"auto"`` / ``"vesin"`` / ``"nv"`` / ``"native"``. Explicit
        non-default values are rejected for graph-routed artifacts.
    neighbor_graph_method : str, default: "auto"
        Carry-all graph builder for graph-form ``.pt2`` artifacts and
        graph-routed ``.pt`` checkpoints
        (``metadata["lower_input_kind"] == "graph"``): ``"auto"`` selects via
        :func:`~deepmd.pt_expt.utils.graph_builder.resolve_auto_graph_builder`
        at each eval call (CUDA: ``vesin`` for one frame if importable, then
        ``nv`` if importable, otherwise ``dense``). Explicit
        ``"dense"`` / ``"ase"`` / ``"cell"`` / ``"vesin"`` / ``"nv"``
        choices are preserved. The CPU-only ``cell`` search runs on the host;
        its graph tensors are transferred to the model device before inference.
        Edge-vector artifacts accept ``"vesin"`` and ``"nv"`` through the same
        option. A non-default value on a nlist artifact raises at construction;
        use ``nlist_backend`` for that path. All builders emit the same neighbor
        set, so the choice is performance-only. Training keeps a separate auto policy
        (:func:`~deepmd.pt_expt.utils.graph_builder.resolve_neighbor_graph_method`)
        that never selects ``vesin``. Consolidating the two knobs into a single
        backend-selection API is deferred to the dense-nlist deprecation.
    neighbor_skin : float, default: 0.0
        Vesin candidate-search skin in angstrom, shared by graph, edge-vector,
        and extended-coordinate inputs. Zero disables Verlet caching.
    **kwargs : dict
        Keyword arguments.
    """

    def __init__(
        self,
        model_file: str,
        output_def: ModelOutputDef,
        *args: Any,
        auto_batch_size: bool | int | AutoBatchSize = True,
        neighbor_list: Optional["ase.neighborlist.NewPrimitiveNeighborList"] = None,
        nlist_backend: str = "auto",
        neighbor_graph_method: str = "auto",
        neighbor_skin: float = 0.0,
        **kwargs: Any,
    ) -> None:
        from deepmd.pt_expt.utils.env import (
            DEVICE,
        )

        self.output_def = output_def
        self.model_path = model_file
        self.neighbor_list = neighbor_list
        # Graph-lower builder selection is resolved once after model metadata
        # identifies the lower ABI.
        self._neighbor_graph_method = neighbor_graph_method
        self._neighbor_skin = neighbor_skin
        # The device the inputs of the model are placed on: the default device,
        # unless a ``.pt2`` archive was compiled for another one.
        self._device = DEVICE
        self._is_pt2 = model_file.endswith(".pt2")
        # Only a compressed ``.pt2`` folds its charge state into constants; a
        # model that reads the condition as an ordinary input needs no rebuild.
        self._charge_state_fold: ChargeStateFold | None = None
        # The charge state the folded tables of the deserialized model were
        # last rebuilt for; ``None`` before the first rebuild.
        self._dpmodel_charge_state: tuple[float, ...] | None = None

        if self._is_pt2:
            self._load_pt2(model_file)
        elif model_file.endswith(".pte"):
            self._load_pte(model_file)
        elif model_file.endswith(".pt"):
            self._load_pt(model_file, head=kwargs.get("head"))
        else:
            raise ValueError(
                f"Unsupported model file '{model_file}' for the pt_expt "
                "backend: expected `.pt2` / `.pte` (deployable archives) or "
                "`.pt` (training checkpoint)."
            )

        # CUDA destination grouping belongs to the graph CSR construction.
        self._vesin_search = VesinNeighborSearch(
            skin=neighbor_skin, sorted=self._device.type != "cuda"
        )

        # Single choke point: self.metadata is set by all three loaders
        # above (_load_pt2 / _load_pte / _load_pt), so this is the one
        # place that sees every model load regardless of archive kind.
        _warn_legacy_edge_vec(self.metadata)
        if self.metadata.get("lower_input_kind") == CANONICAL_LOWER_KIND and (
            self.metadata.get("canonical_index_dtype") != "auto"
            or self.metadata.get("canonical_index_storage") != "byte_words"
        ):
            raise ValueError(
                "Compact canonical graph artifacts require automatic-width byte "
                "indices; re-freeze the model with the current DeePMD-kit version."
            )

        # ``neighbor_graph_method`` selects searches for graph and edge-vector
        # inputs. Extended-coordinate inputs use ``nlist_backend`` instead.
        if neighbor_graph_method != "auto" and getattr(self, "metadata", {}).get(
            "lower_input_kind"
        ) not in {"graph", "edge_vec", CANONICAL_LOWER_KIND}:
            raise ValueError(
                f"neighbor_graph_method={neighbor_graph_method!r} only applies to "
                "graph or edge-vector artifacts (lower_input_kind: 'graph', "
                "'dpa_canonical', or 'edge_vec'). "
                f"This model uses {self.metadata.get('lower_input_kind')!r}; "
                "use nlist_backend to select its neighbor-list builder."
            )

        self._setup_neighbor_backend(nlist_backend)

        if isinstance(auto_batch_size, bool):
            if auto_batch_size:
                self.auto_batch_size = AutoBatchSize()
            else:
                self.auto_batch_size = None
        elif isinstance(auto_batch_size, int):
            self.auto_batch_size = AutoBatchSize(auto_batch_size)
        elif isinstance(auto_batch_size, AutoBatchSize):
            self.auto_batch_size = auto_batch_size
        else:
            raise TypeError("auto_batch_size should be bool, int, or AutoBatchSize")

    @staticmethod
    def _resolve_neighbor_graph_method(
        method: str, device: torch.device, nf: int | None = None
    ) -> str:
        """Validate and optionally resolve the graph builder for ``device``.

        ``"auto"`` is left unresolved when ``nf`` is omitted so construction-
        time setup can defer to :meth:`_build_eval_graph`, where the frame
        count is known and vesin can be gated on ``nf == 1``.
        """
        if method not in ("auto", "dense", "ase", "cell", "vesin", "nv"):
            raise ValueError(
                f"Unknown neighbor_graph_method {method!r}; "
                "expected 'auto', 'dense', 'ase', 'cell', 'vesin', or 'nv'."
            )
        if method != "auto":
            return method
        if nf is None:
            return "auto"

        from deepmd.pt_expt.utils.graph_builder import (
            resolve_auto_graph_builder,
        )

        return resolve_auto_graph_builder(device, nf)

    def _setup_neighbor_backend(self, nlist_backend: str) -> None:
        """Resolve the graph or neighbor-list construction strategy.

        ``"native"`` retains unbuffered construction and ignores
        ``neighbor_skin``: edge-vector artifacts use the batch-aware Vesin/NV
        policy, with dense carry-all edges only when both optional libraries
        are unavailable; nlist artifacts retain native extended coordinates.
        ``"vesin"`` and ``"nv"`` select the corresponding search, raising for
        unavailable or unsupported inputs. ``"auto"`` selects by frame count and
        available libraries, falling back to the native builder when none applies.
        Graph-routed artifacts use ``neighbor_graph_method`` instead and reject
        nlist-specific controls rather than silently changing or ignoring the requested lower.
        Results are unchanged either way; only the neighbor-search cost differs.
        """
        if nlist_backend not in ("auto", "vesin", "nv", "native"):
            raise ValueError(
                f"Unknown nlist_backend '{nlist_backend}'; "
                "expected 'auto', 'vesin', 'nv', or 'native'."
            )
        if self.metadata.get("lower_input_kind") in {"graph", CANONICAL_LOWER_KIND}:
            if self.neighbor_list is not None:
                raise ValueError(
                    "neighbor_list cannot be used with this graph-routed model: "
                    "switching to the nlist lower would change its inference "
                    "semantics. Use neighbor_graph_method='ase' for ASE-based "
                    "graph construction, or load an explicitly exported "
                    "nlist-form artifact."
                )
            if nlist_backend != "auto":
                raise ValueError(
                    f"nlist_backend={nlist_backend!r} only applies to "
                    "nlist-routed artifacts and cannot be used with this "
                    "graph-routed model. Use neighbor_graph_method to select "
                    "the graph builder."
                )
            self._neighbor_graph_method = self._resolve_neighbor_graph_method(
                self._neighbor_graph_method, self._device
            )
            self._nlist_builder = None
            return
        if (
            self.metadata.get("lower_input_kind") == "edge_vec"
            and self._neighbor_graph_method != "auto"
        ):
            if self._neighbor_graph_method not in ("vesin", "nv"):
                raise ValueError(
                    "Edge-vector artifacts support neighbor_graph_method "
                    "'auto', 'vesin', or 'nv'; "
                    f"got {self._neighbor_graph_method!r}."
                )
            if nlist_backend != "auto":
                raise ValueError(
                    "Select only one of neighbor_graph_method and nlist_backend."
                )
            nlist_backend = self._neighbor_graph_method
        is_spin = bool(getattr(self, "_is_spin", False))
        # Native-spin edge artifacts share the energy neighbor strategy.
        # Virtual-atom spin expansion retains the native nlist path.
        ase_provided = self.neighbor_list is not None
        unsupported = (
            "spin models"
            if is_spin and self.metadata.get("lower_input_kind") != "edge_vec"
            else None
        )
        if nlist_backend in ("vesin", "nv"):
            if unsupported is not None:
                raise ValueError(
                    f"nlist_backend={nlist_backend!r} is not supported for {unsupported}; "
                    "use nlist_backend='native' (or 'auto')."
                )
            if ase_provided:
                raise ValueError(
                    f"nlist_backend={nlist_backend!r} conflicts with an explicitly "
                    "supplied ASE neighbor_list; pass only one."
                )
        self._nlist_builder = (
            make_neighbor_list(
                nlist_backend,
                self._device,
                self._neighbor_skin,
                return_mode=(
                    "edges"
                    if self.metadata.get("lower_input_kind") == "edge_vec"
                    else "extended"
                ),
            )
            if unsupported is None and not ase_provided
            else None
        )

    def _init_from_model_json(self, model_json_str: str) -> None:
        """Deserialize model.json and derive model API from the dpmodel instance.

        The deserialized model is placed on the device of the evaluator, which
        a ``.pt2`` loader resolves from its package before calling this.
        """
        from deepmd.pt_expt.model.model import (
            BaseModel,
        )
        from deepmd.pt_expt.utils.serialization import (
            _json_to_numpy,
        )

        model_dict = json.loads(model_json_str)
        model_dict = _json_to_numpy(model_dict)
        model_data = model_dict["model"]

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
        # Archive loading stages raw storages on CPU before restoring their
        # recorded devices, including when the caller selects another default.
        with torch.device("cpu"):
            exported = torch.export.load(model_file, extra_files=extra_files)
        self.exported_module = exported.module()
        mds = extra_files["model_def_script.json"]
        self._model_def_script = json.loads(mds) if mds else {}
        md = extra_files["metadata.json"]
        if not md:
            raise ValueError(
                f"Invalid .pte file '{model_file}': missing 'metadata.json'"
            )
        self.metadata = json.loads(md)

        model_json_str = extra_files["model.json"]
        if model_json_str:
            self._init_from_model_json(model_json_str)
        else:
            self._init_from_metadata()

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

        from deepmd.pt_expt.utils.serialization import (
            PT2_EXTRA_PREFIX,
        )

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
            md = zf.read(md_entry).decode("utf-8")
            model_json_str = ""
            if model_json_entry in names:
                model_json_str = zf.read(model_json_entry).decode("utf-8")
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

        self.metadata = json.loads(md)
        self._model_def_script = json.loads(mds) if mds else {}
        if model_json_str:
            self._init_from_model_json(model_json_str)
        else:
            self._init_from_metadata()

        # Load the AOTInductor model package (.pt2 ZIP archive).
        # Uses torch._inductor.aoti_load_package (private API, stable since PyTorch 2.6).
        self._pt2_runner = aoti_load_package(model_file)
        self.exported_module = None

        self._charge_state_fold = ChargeStateFold.load(
            model_file, self.metadata, self._pt2_runner, self._device
        )

    def _load_pt(self, model_file: str, head: str | int | None = None) -> None:
        """Load a `.pt` training checkpoint (eager mode, no torch.export)."""
        from deepmd.pt_expt.entrypoints.main import (
            load_checkpoint_model,
        )

        # Match the training resume path (training.py:712) — weights_only=True
        # avoids unpickling arbitrary code from untrusted checkpoints.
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

        model, model_params = load_checkpoint_model(state_dict, head)
        # Preserve the canonical branch actually loaded for downstream exporters.
        self._selected_head = head
        model = model.to(self._device).eval()

        from deepmd.pt_expt.model.graph_lower import (
            model_uses_graph_lower,
        )

        use_graph_lower = model_uses_graph_lower(model)
        topology_names = model.atomic_model.required_topologies()
        self._dpmodel = model
        self._is_spin = (
            model_params.get("type") == "spin_ener" or "spin" in model_params
        )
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

    def get_rcut(self) -> float:
        """Get the cutoff radius of this model."""
        return self._rcut

    def get_ntypes(self) -> int:
        """Get the number of atom types of this model."""
        if self._type_map:
            return len(self._type_map)
        return int(self.metadata.get("ntypes", 0))

    def get_type_map(self) -> list[str]:
        """Get the type map (element name of the atom types) of this model."""
        return self._type_map

    def get_dim_fparam(self) -> int:
        """Get the number (dimension) of frame parameters of this DP."""
        if self._dpmodel is not None:
            return self._dpmodel.get_dim_fparam()
        return int(self.metadata["dim_fparam"])

    def has_default_fparam(self) -> bool:
        """Check if the model has default frame parameters."""
        if self._dpmodel is not None:
            return bool(self._dpmodel.has_default_fparam())
        return bool(self.metadata.get("has_default_fparam", False))

    def get_dim_aparam(self) -> int:
        """Get the number (dimension) of atomic parameters of this DP."""
        if self._dpmodel is not None:
            return self._dpmodel.get_dim_aparam()
        return int(self.metadata["dim_aparam"])

    def has_chg_spin_ebd(self) -> bool:
        """Check whether the model uses a dedicated charge_spin input."""
        if self._dpmodel is not None:
            return bool(self._dpmodel.has_chg_spin_ebd())
        return bool(self.metadata.get("has_chg_spin_ebd", self.get_dim_chg_spin() > 0))

    def has_default_chg_spin(self) -> bool:
        """Check whether the model has a default charge_spin fallback.

        ``has_default_chg_spin`` was merged into ``get_default_chg_spin`` on
        the live-model interfaces; this DeepEval wrapper method is kept for
        API stability and computes the predicate directly.
        """
        if self._dpmodel is not None:
            return self._dpmodel.get_default_chg_spin() is not None
        return bool(
            self.metadata.get(
                "has_default_chg_spin",
                self.metadata.get("default_chg_spin") is not None,
            )
        )

    def get_dim_chg_spin(self) -> int:
        """Get the width of the conditioning input of the compiled forward.

        This gates whether a forward pass is handed a condition tensor, and is
        zero both for a model that carries no charge/spin conditioning and for
        a compressed one, whose condition lives in frozen tables rather than in
        an input.
        """
        if self._dpmodel is not None:
            return self._dpmodel.get_dim_chg_spin()
        return int(self.metadata.get("dim_chg_spin", 0))

    def _no_runtime_condition_reason(self) -> str:
        """Explain why the loaded model serves no runtime charge state.

        A conditioning width of zero has two causes that call for different
        answers. A model built without a charge state embedding carries no
        condition at all. A charge-conditioned one reports zero because
        compression folded its state into frozen tables: it still carries a
        condition, but moving to another one means rebuilding those tables,
        and only a ``.pt2`` archive ships that rebuild beside its inference
        lower.

        Returns
        -------
        str
            The reason, phrased to complete a sentence about this model.
        """
        if not self.has_chg_spin_ebd():
            return "this model carries no charge/spin conditioning."
        return (
            "this model's charge state is folded into its compressed tables "
            "rather than read as an input, and the artifact it was loaded "
            "from ships no rebuild of those tables, so it serves only the "
            "state it was compressed against. Freeze the compressed model as "
            "a .pt2 archive, which carries that rebuild."
        )

    def _apply_charge_state(self, charge_spin: np.ndarray | None = None) -> None:
        """Serve a charge/spin condition that the compiled forward cannot read.

        A compressed descriptor folds its condition into frozen tables that
        reach the lower as constants, leaving the forward with no conditioning
        argument. Rebuilding those tables is the whole mechanism for such a
        model, and it travels with the archive rather than with the loader, so
        a requested condition that no rebuild can reach is an error rather
        than an argument to drop.

        Rebuilding overwrites loaded module state and is therefore not safe to
        interleave with a forward pass; evaluation is single-threaded.

        Parameters
        ----------
        charge_spin : np.ndarray, optional
            The requested condition. A folded model falls back to the state
            its snapshot was frozen against when none is given.

        Raises
        ------
        ValueError
            If the loaded model cannot serve the requested condition.
        """
        state = self._folded_charge_state(charge_spin)
        if state is not None:
            self._charge_state_fold.apply(state)

    def _apply_dpmodel_charge_state(self, charge_spin: np.ndarray | None) -> None:
        """Serve a charge/spin condition to the folded tables of the deserialized model.

        The deserialized model of an archive with a fold carries the
        compressed descriptor of the archive, whose fused kernel reads the
        frozen tables in place of its condition argument. Those tables are
        rebuilt whenever another state is requested, so that the kernel and
        the reference path evaluate the same condition.

        Parameters
        ----------
        charge_spin : np.ndarray, optional
            The requested condition. A folded model falls back to the state
            its snapshot was frozen against when none is given.

        Raises
        ------
        ValueError
            If the loaded model cannot serve the requested condition.
        """
        state = self._folded_charge_state(charge_spin)
        if state is None or state == self._dpmodel_charge_state:
            return
        learned, _ = self._dpmodel.atomic_model.fused_decomposition()
        learned.descriptor.apply_charge_state(state)
        self._dpmodel_charge_state = state

    def _folded_charge_state(
        self, charge_spin: np.ndarray | None
    ) -> tuple[float, ...] | None:
        """Resolve the charge state the folded tables serve for a request.

        Parameters
        ----------
        charge_spin : np.ndarray, optional
            The requested condition. A folded model falls back to the state
            its snapshot was frozen against when none is given.

        Returns
        -------
        tuple[float, ...] or None
            The state, or ``None`` when the model folds no condition.

        Raises
        ------
        ValueError
            If the loaded model cannot serve the requested condition.
        """
        fold = self._charge_state_fold
        if fold is None:
            if charge_spin is not None and self.get_dim_chg_spin() == 0:
                raise ValueError(
                    f"charge_spin was given, but {self._no_runtime_condition_reason()}"
                )
            return None
        if charge_spin is None:
            charge_spin = self.metadata["default_chg_spin"]
        return single_charge_state(charge_spin, fold.width)

    def _make_charge_spin_input(
        self, nframes: int, charge_spin: np.ndarray | None = None
    ) -> torch.Tensor | None:
        """Serve a charge/spin condition and build the input the forward reads.

        The condition reaches the model by one of two routes, and this takes
        whichever the model was frozen with, so that a caller does not depend
        on it. A forward that reads the condition as an ordinary input gets it
        as the returned tensor; a forward compiled without that input has the
        condition applied to its constants by :meth:`_apply_charge_state` and
        receives no tensor.

        Parameters
        ----------
        nframes : int
            Number of frames the returned tensor covers.
        charge_spin : np.ndarray, optional
            The requested condition, reshape-compatible with
            ``(nframes, dim_chg_spin)``. Defaults to the condition stored in
            the model.

        Returns
        -------
        torch.Tensor or None
            The condition with shape ``(nframes, dim_chg_spin)``, or ``None``
            when the compiled forward takes no conditioning input.

        Raises
        ------
        ValueError
            If the model reads a condition as an input and neither the caller
            nor the model supplies one.
        """
        self._apply_charge_state(charge_spin)
        return self._charge_spin_tensor(nframes, charge_spin, self.get_dim_chg_spin())

    def _make_dpmodel_charge_spin_input(
        self, nframes: int, charge_spin: np.ndarray | None = None
    ) -> torch.Tensor | None:
        """Serve the condition to the deserialized model used for introspection.

        A compressed descriptor reads its stored state and folded tables,
        whereas an uncompressed descriptor reads a runtime tensor. All
        introspection routes use this boundary to select the requested state.

        Parameters
        ----------
        nframes : int
            Number of frames the returned tensor covers.
        charge_spin : np.ndarray, optional
            The requested condition. Defaults to the condition stored in the
            model.

        Returns
        -------
        torch.Tensor or None
            The condition with shape ``(nframes, dim_chg_spin)``, or ``None``
            for a model that carries no charge/spin conditioning.
        """
        self._apply_dpmodel_charge_state(charge_spin)
        return self._charge_spin_tensor(
            nframes, charge_spin, self._dpmodel.get_dim_chg_spin()
        )

    def _charge_spin_tensor(
        self, nframes: int, charge_spin: np.ndarray | None, dim_chg_spin: int
    ) -> torch.Tensor | None:
        """Validate a condition of the given width and broadcast it per frame.

        Parameters
        ----------
        nframes : int
            Number of frames the returned tensor covers.
        charge_spin : np.ndarray, optional
            The requested condition, reshape-compatible with
            ``(nframes, dim_chg_spin)``. Defaults to the condition stored in
            the model.
        dim_chg_spin : int
            Width of the condition the consumer reads; zero if it reads none.

        Returns
        -------
        torch.Tensor or None
            The condition with shape ``(nframes, dim_chg_spin)``, or ``None``
            when the consumer takes no conditioning input.

        Raises
        ------
        ValueError
            If a condition is read and neither the caller nor the model
            supplies one.
        """
        if dim_chg_spin == 0:
            return None
        if charge_spin is not None:
            return torch.tensor(
                charge_states_per_frame(charge_spin, nframes, dim_chg_spin),
                dtype=torch.float64,
                device=self._device,
            )
        default_chg_spin = self.metadata.get("default_chg_spin")
        if default_chg_spin is None:
            raise ValueError(
                "charge_spin is required for this model but was not provided, "
                "and no default_chg_spin is stored in the model."
            )
        if hasattr(default_chg_spin, "cpu"):
            default_chg_spin = default_chg_spin.cpu().numpy()
        return (
            torch.tensor(
                single_charge_state(default_chg_spin, dim_chg_spin),
                dtype=torch.float64,
                device=self._device,
            )
            .view(1, dim_chg_spin)
            .expand(nframes, -1)
            .contiguous()
        )

    @property
    def model_type(self) -> type["DeepEvalWrapper"]:
        """The evaluator of the model type."""
        if self._dpmodel is not None:
            model_output_type = self._dpmodel.model_output_type()
            var_name = self._dpmodel.get_var_name()
        else:
            # Metadata-only mode: derive the output-type set from the
            # fitting_output_defs names.  `model_output_type()` on a
            # dpmodel is the same set — just the base output names, not
            # their derived `*_redu` / `*_derv_*` twins.
            model_output_type = [
                d.name for d in self._model_output_def.def_outp.get_data().values()
            ]
            var_name = None
        if "energy" in model_output_type:
            return DeepPot
        elif "dos" in model_output_type:
            return DeepDOS
        elif "dipole" in model_output_type:
            return DeepDipole
        elif "polar" in model_output_type or "polarizability" in model_output_type:
            return DeepPolar
        elif "wfc" in model_output_type:
            return DeepWFC
        elif var_name is not None and var_name in model_output_type:
            return DeepProperty
        else:
            raise RuntimeError("Unknown model type")

    def get_sel_type(self) -> list[int]:
        """Get the selected atom types of this model.

        Only atoms with selected atom types have atomic contribution
        to the result of the model.
        If returning an empty list, all atom types are selected.
        """
        if self._dpmodel is not None:
            return self._dpmodel.get_sel_type()
        # Metadata-only mode: read the `sel_type` field populated by
        # `_collect_metadata`.  Missing field → `[]` (every type
        # selected), matching the dpmodel default for energy models.
        return [int(t) for t in self.metadata.get("sel_type", [])]

    def get_numb_dos(self) -> int:
        """Get the number of DOS."""
        if self._dpmodel is not None:
            return int(self._dpmodel.get_numb_dos())
        # Metadata-only mode: the width is the shape of the ``dos`` output.
        out_defs = self._model_output_def.get_data()
        if "dos" in out_defs:
            return int(out_defs["dos"].shape[0])
        return 0

    def get_var_name(self) -> str:
        """Get the name of the property (property models only)."""
        if self._dpmodel is not None and self._dpmodel.get_var_name() is not None:
            return self._dpmodel.get_var_name()
        raise NotImplementedError(
            "get_var_name is only available for property models with the "
            "reconstructed dpmodel (not in metadata-only mode)."
        )

    def get_task_dim(self) -> int:
        """Get the output dimension of the property (property models only)."""
        if self._dpmodel is not None:
            return self._dpmodel.get_task_dim()
        raise NotImplementedError(
            "get_task_dim is only available for property models with the "
            "reconstructed dpmodel (not in metadata-only mode)."
        )

    def get_intensive(self) -> bool:
        """Whether the property is intensive (property models only)."""
        if self._dpmodel is not None:
            return self._dpmodel.get_intensive()
        raise NotImplementedError(
            "get_intensive is only available for property models with the "
            "reconstructed dpmodel (not in metadata-only mode)."
        )

    def get_has_efield(self) -> bool:
        """Check if the model has efield."""
        return False

    def get_has_spin(self) -> bool:
        """Check if the model has spin atom types."""
        return self._is_spin

    def get_use_spin(self) -> list[bool]:
        """Get the per-type spin usage of this model."""
        if not self._is_spin:
            return []
        if self._dpmodel is not None:
            return self._dpmodel.spin.use_spin.tolist()
        return [bool(v) for v in self.metadata.get("use_spin", [])]

    def get_ntypes_spin(self) -> int:
        """Get the number of spin atom types of this model. Only used in old implement."""
        return 0

    def eval(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        atomic: bool = False,
        fparam: np.ndarray | None = None,
        aparam: np.ndarray | None = None,
        charge_spin: np.ndarray | None = None,
        **kwargs: Any,
    ) -> dict[str, np.ndarray]:
        """Evaluate the energy, force and virial by using this DP.

        Parameters
        ----------
        coords
            The coordinates of atoms.
            The array should be of size nframes x natoms x 3
        cells
            The cell of the region.
            If None then non-PBC is assumed, otherwise using PBC.
            The array should be of size nframes x 9
        atom_types
            The atom types
            The list should contain natoms ints
        atomic
            Calculate the atomic energy and virial
        fparam
            The frame parameter.
            The array can be of size :
            - nframes x dim_fparam.
            - dim_fparam. Then all frames are assumed to be provided with the same fparam.
        aparam
            The atomic parameter
            The array can be of size :
            - nframes x natoms x dim_aparam.
            - natoms x dim_aparam. Then all frames are assumed to be provided with the same aparam.
            - dim_aparam. Then all frames and atoms are provided with the same aparam.
        charge_spin
            The charge and spin values for each frame.
            The array should be reshape-compatible with nframes x 2, where the first
            column is charge and the second column is spin. If the model has
            add_chg_spin_ebd=True and no default_chg_spin is set, this parameter is
            required. If default_chg_spin is configured, this parameter is optional
            and will override the default.
        **kwargs
            Other parameters

        Returns
        -------
        output_dict : dict
            The output of the evaluation. The keys are the names of the output
            variables, and the values are the corresponding output arrays.
        """
        atom_types = np.array(atom_types, dtype=np.int32)
        coords = np.array(coords)
        if cells is not None:
            cells = np.array(cells)
        natoms, numb_test = self._get_natoms_and_nframes(
            coords, atom_types, len(atom_types.shape) > 1
        )
        fparam, aparam = _standardize_fparam_aparam(
            fparam,
            aparam,
            numb_test,
            natoms,
            self.get_dim_fparam(),
            self.get_dim_aparam(),
        )
        request_defs = self._get_request_defs(atomic)
        spins = kwargs.get("spin")
        if self._is_spin and spins is None:
            raise ValueError(
                "This is a spin model but no `spin` argument was provided. "
                "Please call eval(..., spin=spin_array)."
            )
        if not self._is_spin and spins is not None:
            raise ValueError(
                "This is not a spin model but a `spin` argument was provided. "
                "Please call eval(...) without the `spin` argument."
            )
        if spins is not None:
            spins = np.array(spins)
            out = self._eval_func(self._eval_model_spin, numb_test, natoms)(
                coords,
                cells,
                atom_types,
                spins,
                fparam,
                aparam,
                request_defs,
                charge_spin,
            )
        else:
            out = self._eval_func(self._eval_model, numb_test, natoms)(
                coords,
                cells,
                atom_types,
                fparam,
                aparam,
                request_defs,
                charge_spin,
            )
        return dict(
            zip(
                [x.name for x in request_defs],
                out,
                strict=True,
            )
        )

    def _get_request_defs(self, atomic: bool) -> list[OutputVariableDef]:
        """Get the requested output definitions."""
        if atomic:
            return list(self.output_def.var_defs.values())
        else:
            return [
                x
                for x in self.output_def.var_defs.values()
                if x.category
                in (
                    OutputVariableCategory.OUT,
                    OutputVariableCategory.REDU,
                    OutputVariableCategory.DERV_R,
                    OutputVariableCategory.DERV_C_REDU,
                )
            ]

    def _eval_func(self, inner_func: Callable, numb_test: int, natoms: int) -> Callable:
        """Wrapper method with auto batch size."""
        if self.auto_batch_size is not None:

            def eval_func(*args: Any, **kwargs: Any) -> Any:
                return self.auto_batch_size.execute_all(
                    inner_func, numb_test, natoms, *args, **kwargs
                )

        else:
            eval_func = inner_func
        return eval_func

    def _get_natoms_and_nframes(
        self,
        coords: np.ndarray,
        atom_types: np.ndarray,
        mixed_type: bool = False,
    ) -> tuple[int, int]:
        if mixed_type:
            natoms = len(atom_types[0])
        else:
            natoms = len(atom_types)
        if natoms == 0:
            assert coords.size == 0
        else:
            coords = np.reshape(np.array(coords), [-1, natoms * 3])
        nframes = coords.shape[0]
        return natoms, nframes

    def _build_nlist_native(
        self,
        coords: torch.Tensor,
        cells: torch.Tensor | None,
        atom_types: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build extended coords, atype, nlist, mapping using native nlist.

        Parameters
        ----------
        coords : torch.Tensor
            Coordinates, shape (nframes, natoms, 3).
        cells : torch.Tensor or None
            Cell vectors, shape (nframes, 9). None for non-PBC.
        atom_types : torch.Tensor
            Atom types, shape (nframes, natoms).

        Returns
        -------
        extended_coord, extended_atype, nlist, mapping
            All as torch.Tensor on the same device as inputs.
        """
        nframes = coords.shape[0]
        natoms = coords.shape[1]
        rcut = self._rcut
        sel = self._sel
        mixed_types = self._mixed_types

        # Model-level pair exclusion is a nlist-BUILD transform (decision
        # #18/A4): fold it in here; the exported dense lower consumes a
        # pre-excluded nlist and never re-applies it.
        pair_excl = self._model_pair_excl()
        if self._nlist_builder is not None:
            # O(N) cell-list strategy (e.g. vesin): builds the same extended
            # representation.  Match the native builder's type handling
            # (``distinguish_types=not mixed_types``) so consumers that bypass
            # ``forward_common_lower``'s ``format_nlist`` -- e.g.
            # ``eval_descriptor`` calling the descriptor directly -- receive the
            # type-distinguished nlist a non-mixed-type descriptor expects.  The
            # main eval path is unaffected (its ``format_nlist`` re-formats).
            extended_coord, extended_atype, nlist, mapping = self._nlist_builder.build(
                coords, atom_types, cells, rcut, sel, pair_excl=pair_excl
            )
            if not mixed_types:
                nlist = nlist_distinguish_types(nlist, extended_atype, sel)
            return extended_coord, extended_atype, nlist, mapping

        if cells is not None:
            box_input = cells.reshape(nframes, 3, 3)
            coord_normalized = normalize_coord(coords, box_input)
        else:
            coord_normalized = coords

        extended_coord, extended_atype, mapping = extend_coord_with_ghosts(
            coord_normalized,
            atom_types,
            cells,
            rcut,
        )
        nlist = build_neighbor_list(
            extended_coord,
            extended_atype,
            natoms,
            rcut,
            sel,
            distinguish_types=not mixed_types,
            pair_excl=pair_excl,
        )
        extended_coord = extended_coord.reshape(nframes, -1, 3)
        return extended_coord, extended_atype, nlist, mapping

    def _build_nlist_ase(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Build extended coords, atype, nlist, mapping using ASE neighbor list.

        Handles multiple frames by building per frame and padding to
        a common nall.

        Parameters
        ----------
        coords : np.ndarray
            Coordinates, shape (nframes, natoms, 3).
        cells : np.ndarray or None
            Cell vectors, shape (nframes, 9). None for non-PBC.
        atom_types : np.ndarray
            Atom types, shape (nframes, natoms).

        Returns
        -------
        extended_coord, extended_atype, nlist, mapping
        """
        nframes = coords.shape[0]
        frame_results = []
        for ff in range(nframes):
            ec, ea, nl, mp = self._build_nlist_ase_single(
                coords[ff],
                cells[ff] if cells is not None else None,
                atom_types[ff],
            )
            frame_results.append((ec, ea, nl, mp))
        # Pad to max nall across frames
        max_nall = max(ec.shape[0] for ec, _, _, _ in frame_results)
        ext_coords, ext_atypes, nlists, mappings = [], [], [], []
        for ec, ea, nl, mp in frame_results:
            pad = max_nall - ec.shape[0]
            if pad > 0:
                ec = np.concatenate(
                    [ec, np.zeros((pad, 3), dtype=ec.dtype)],
                    axis=0,
                )
                ea = np.concatenate(
                    [ea, np.full(pad, -1, dtype=ea.dtype)],
                    axis=0,
                )
                mp = np.concatenate(
                    [mp, np.zeros(pad, dtype=mp.dtype)],
                    axis=0,
                )
            ext_coords.append(ec)
            ext_atypes.append(ea)
            nlists.append(nl)
            mappings.append(mp)
        extended_atype = np.stack(ext_atypes, axis=0)
        nlist = np.stack(nlists, axis=0)
        # Model-level pair exclusion is a nlist-BUILD transform (decision
        # #18/A4): fold it in here, like the native builder path.
        from deepmd.dpmodel.utils.nlist import (
            apply_pair_exclusion_nlist,
        )

        nlist = apply_pair_exclusion_nlist(
            nlist, extended_atype, self._model_pair_excl()
        )
        return (
            np.stack(ext_coords, axis=0),
            extended_atype,
            nlist,
            np.stack(mappings, axis=0),
        )

    def _build_nlist_ase_single(
        self,
        positions: np.ndarray,
        cell: np.ndarray | None,
        atype: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Build extended coords, atype, nlist, mapping for a single frame.

        Parameters
        ----------
        positions : np.ndarray
            Atom positions, shape (natoms, 3).
        cell : np.ndarray or None
            Cell vector, shape (9,). None for non-PBC.
        atype : np.ndarray
            Atom types, shape (natoms,).

        Returns
        -------
        extended_coord : np.ndarray, shape (nall, 3)
        extended_atype : np.ndarray, shape (nall,)
        nlist : np.ndarray, shape (nloc, nsel)
        mapping : np.ndarray, shape (nall,)
        """
        sel = self._sel
        mixed_types = self._mixed_types
        nsel = sum(sel)

        natoms = positions.shape[0]
        cell_3x3 = (
            cell.reshape(3, 3)
            if cell is not None
            else np.zeros((3, 3), dtype=np.float64)
        )
        pbc = np.repeat(cell is not None, 3)

        nl = self.neighbor_list
        nl.bothways = True
        nl.self_interaction = False
        if nl.update(pbc, cell_3x3, positions):
            nl.build(pbc, cell_3x3, positions)

        first_neigh = nl.first_neigh.copy()
        pair_second = nl.pair_second.copy()
        offset_vec = nl.offset_vec.copy()

        # Identify ghost atoms (out-of-box neighbors)
        out_mask = np.any(offset_vec != 0, axis=1)
        out_idx = pair_second[out_mask]
        out_offset = offset_vec[out_mask]
        out_coords = positions[out_idx] + out_offset.dot(cell_3x3)
        out_atype = atype[out_idx]

        nloc = natoms
        nghost = out_idx.size

        # Extended arrays (no leading frame dimension)
        extended_coord = np.concatenate((positions, out_coords), axis=0)
        extended_atype = np.concatenate((atype, out_atype))
        mapping = np.concatenate(
            (np.arange(nloc, dtype=np.int32), out_idx.astype(np.int32))
        )

        # Remap neighbor indices: ghost atoms get new indices [nloc, nloc+nghost)
        ghost_remap = pair_second.copy()
        ghost_remap[out_mask] = np.arange(nloc, nloc + nghost, dtype=np.int64)

        # Build nlist: vectorized CSR-to-dense conversion
        rcut = self._rcut
        counts = np.diff(first_neigh)
        max_nn = int(counts.max()) if counts.size > 0 else 0

        # CSR to dense: (nloc, max_nn) neighbor index array, padded with -1
        col_idx = np.arange(len(ghost_remap), dtype=np.int64) - np.repeat(
            first_neigh[:-1], counts
        )
        row_idx = np.repeat(np.arange(nloc, dtype=np.int64), counts)
        dense_idx = np.full((nloc, max_nn), -1, dtype=np.int64)
        dense_idx[row_idx, col_idx] = ghost_remap

        # Compute all distances at once
        valid = dense_idx >= 0
        lookup = np.where(valid, dense_idx, 0)
        neigh_coords = extended_coord[lookup]  # (nloc, max_nn, 3)
        dists = np.linalg.norm(
            neigh_coords - positions[:, None, :], axis=-1
        )  # (nloc, max_nn)

        # Mask invalid and out-of-range, sort by distance
        valid &= dists <= rcut
        dists = np.where(valid, dists, np.inf)
        order = np.argsort(dists, axis=-1)
        sorted_idx = np.take_along_axis(dense_idx, order, axis=-1)
        sorted_valid = np.take_along_axis(valid, order, axis=-1)

        # Take first nsel neighbors, pad if fewer than nsel
        if max_nn >= nsel:
            nlist = sorted_idx[:, :nsel]
            nlist = np.where(sorted_valid[:, :nsel], nlist, -1)
        else:
            nlist = np.full((nloc, nsel), -1, dtype=np.int64)
            nlist[:, :max_nn] = np.where(sorted_valid, sorted_idx, -1)

        if not mixed_types:
            # nlist_distinguish_types expects (nframes, nloc, nsel)
            nlist = nlist_distinguish_types(
                nlist[None],
                extended_atype[None],
                sel,
            )[0]

        return extended_coord, extended_atype, nlist, mapping

    def _prepare_nlist_inputs(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        fparam: np.ndarray | None,
        aparam: np.ndarray | None,
        charge_spin: np.ndarray | None = None,
    ) -> tuple:
        """Prepare the extended-coordinate and padded-neighbor-list inputs.

        Returns
        -------
        tuple
            (ext_coord_t, ext_atype_t, nlist_t, mapping_t,
             fparam_t, aparam_t, charge_spin_t, nframes, natoms)
        """
        nframes = coords.shape[0]
        if len(atom_types.shape) == 1:
            natoms = len(atom_types)
            atom_types = np.tile(atom_types, nframes).reshape(nframes, -1)
        else:
            natoms = len(atom_types[0])

        coord_input = coords.reshape(nframes, natoms, 3)
        if self.neighbor_list is not None:
            # ASE path: builds nlist in numpy, then convert to tensors
            extended_coord, extended_atype, nlist, mapping = self._build_nlist_ase(
                coord_input,
                cells,
                atom_types,
            )
            ext_coord_t = torch.tensor(
                extended_coord, dtype=torch.float64, device=self._device
            )
            ext_atype_t = torch.tensor(
                extended_atype, dtype=torch.int64, device=self._device
            )
            nlist_t = torch.tensor(nlist, dtype=torch.int64, device=self._device)
            mapping_t = torch.tensor(mapping, dtype=torch.int64, device=self._device)
        else:
            # Native path: convert to tensors first so array-API functions
            # use the torch backend (runs on the device of the model).
            coord_t = torch.tensor(
                coord_input, dtype=torch.float64, device=self._device
            )
            atype_t = torch.tensor(atom_types, dtype=torch.int64, device=self._device)
            cells_t = (
                torch.tensor(cells, dtype=torch.float64, device=self._device)
                if cells is not None
                else None
            )
            ext_coord_t, ext_atype_t, nlist_t, mapping_t = self._build_nlist_native(
                coord_t,
                cells_t,
                atype_t,
            )

        fparam_t, aparam_t = self._prepare_optional_lower_inputs(
            fparam, aparam, nframes, natoms, self._device
        )
        charge_spin_t = self._make_charge_spin_input(nframes, charge_spin)

        return (
            ext_coord_t,
            ext_atype_t,
            nlist_t,
            mapping_t,
            fparam_t,
            aparam_t,
            charge_spin_t,
            nframes,
            natoms,
        )

    def _prepare_inputs(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        fparam: np.ndarray | None,
        aparam: np.ndarray | None,
        charge_spin: np.ndarray | None = None,
    ) -> tuple[tuple[torch.Tensor | None, ...], torch.Tensor, int, int]:
        """Prepare lower-interface inputs and the output fold-back mapping."""
        if (
            self.metadata.get("lower_input_kind") == "edge_vec"
            and self._nlist_builder is not None
            and self.neighbor_list is None
        ):
            nframes = coords.shape[0]
            if len(atom_types.shape) == 1:
                natoms = len(atom_types)
                atom_types = np.tile(atom_types, nframes).reshape(nframes, -1)
            else:
                natoms = len(atom_types[0])
            coord_t = torch.tensor(
                coords.reshape(nframes, natoms, 3),
                dtype=torch.float64,
                device=self._device,
            )
            atype_t = torch.tensor(atom_types, dtype=torch.int64, device=self._device)
            cells_t = (
                torch.tensor(cells, dtype=torch.float64, device=self._device)
                if cells is not None
                else None
            )
            edge_schema = self._nlist_builder.build(
                coord_t,
                atype_t,
                cells_t,
                self._rcut,
                self._sel,
                return_mode="edges",
            )
            fparam_t, aparam_t = self._prepare_optional_lower_inputs(
                fparam,
                aparam,
                nframes,
                natoms,
                self._device,
            )
            charge_spin_t = self._make_charge_spin_input(nframes, charge_spin)
            model_inputs = (
                edge_schema.coord,
                edge_schema.atype,
                edge_schema.edge_index,
                edge_schema.edge_vec,
                edge_schema.edge_scatter_index,
                edge_schema.edge_mask,
                fparam_t,
                aparam_t,
                charge_spin_t,
            )
            mapping_t = torch.arange(
                natoms, dtype=torch.int64, device=self._device
            ).reshape(1, natoms)
            mapping_t = mapping_t.expand(nframes, -1).contiguous()
            return model_inputs, mapping_t, nframes, natoms

        (
            ext_coord_t,
            ext_atype_t,
            nlist_t,
            mapping_t,
            fparam_t,
            aparam_t,
            charge_spin_t,
            nframes,
            natoms,
        ) = self._prepare_nlist_inputs(
            coords, cells, atom_types, fparam, aparam, charge_spin
        )
        if self.metadata.get("lower_input_kind") == "edge_vec":
            edge_schema = edge_schema_from_extended(
                ext_coord_t,
                ext_atype_t[:, :natoms],
                nlist_t,
                mapping_t,
            )
            model_inputs = (
                edge_schema.coord,
                edge_schema.atype,
                edge_schema.edge_index,
                edge_schema.edge_vec,
                edge_schema.edge_scatter_index,
                edge_schema.edge_mask,
                fparam_t,
                aparam_t,
                charge_spin_t,
            )
        else:
            model_inputs = (
                ext_coord_t,
                ext_atype_t,
                nlist_t,
                mapping_t,
                fparam_t,
                aparam_t,
                charge_spin_t,
            )
        return model_inputs, mapping_t, nframes, natoms

    def _prepare_optional_lower_inputs(
        self,
        fparam: np.ndarray | None,
        aparam: np.ndarray | None,
        nframes: int,
        natoms: int,
        device: torch.device,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Prepare optional frame and atomic parameters for lower interfaces."""
        if fparam is not None:
            fparam_t = torch.tensor(
                fparam.reshape(nframes, self.get_dim_fparam()),
                dtype=torch.float64,
                device=device,
            )
        elif self.get_dim_fparam() > 0:
            # Compiled lower interfaces require a tensor for frame parameters;
            # omitted values use the defaults stored in the model metadata.
            default_fp = self.metadata.get("default_fparam")
            if default_fp is None:
                raise ValueError(
                    f"fparam is required for this model (dim_fparam={self.get_dim_fparam()}) "
                    "but was not provided, and no default_fparam is stored in the model."
                )
            fparam_t = (
                torch.tensor(default_fp, dtype=torch.float64, device=device)
                .unsqueeze(0)
                .expand(nframes, -1)
                .contiguous()
            )
        else:
            fparam_t = None

        if aparam is not None:
            aparam_t = torch.tensor(
                aparam.reshape(nframes, natoms, self.get_dim_aparam()),
                dtype=torch.float64,
                device=device,
            )
        elif self.get_dim_aparam() > 0:
            # Atomic parameters have no model-level default.
            raise ValueError(
                f"aparam is required for this model (dim_aparam={self.get_dim_aparam()}) "
                "but was not provided."
            )
        else:
            aparam_t = None
        return fparam_t, aparam_t

    def _eval_model(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        fparam: np.ndarray | None,
        aparam: np.ndarray | None,
        request_defs: list[OutputVariableDef],
        charge_spin: np.ndarray | None = None,
    ) -> tuple[np.ndarray, ...]:
        if self.metadata.get("lower_input_kind") in {"graph", CANONICAL_LOWER_KIND}:
            return self._eval_model_graph(
                coords, cells, atom_types, fparam, aparam, request_defs, charge_spin
            )
        model_inputs, mapping_t, nframes, natoms = self._prepare_inputs(
            coords, cells, atom_types, fparam, aparam, charge_spin
        )
        if self._is_pt2:
            # AOTInductor's __call__ unflattens output using stored out_spec,
            # returning a dict just like the .pte module.
            # It also filters non-tensor args automatically, matching the
            # export-time signature where None args were excluded.
            model_ret = self._pt2_runner(*model_inputs)
        else:
            model_ret = self.exported_module(*model_inputs)

        # Apply communicate_extended_output to map extended atoms → local atoms
        do_atomic_virial = any(
            x.category == OutputVariableCategory.DERV_C for x in request_defs
        )
        model_predict = communicate_extended_output(
            model_ret,
            self._model_output_def,
            mapping_t,
            do_atomic_virial=do_atomic_virial,
        )

        # Translate internal keys to backend names and collect results
        results = []
        for odef in request_defs:
            # odef.name is the internal key (e.g. "energy_derv_r")
            # _OUTDEF_DP2BACKEND maps it to backend name (e.g. "force")
            # but model_predict uses internal keys from communicate_extended_output
            if odef.name in model_predict:
                shape = self._get_output_shape(odef, nframes, natoms)
                if model_predict[odef.name] is not None:
                    out = model_predict[odef.name].detach().cpu().numpy().reshape(shape)
                else:
                    out = np.full(shape, np.nan, dtype=GLOBAL_NP_FLOAT_PRECISION)
                results.append(out)
            else:
                shape = self._get_output_shape(odef, nframes, natoms)
                results.append(
                    np.full(np.abs(shape), np.nan, dtype=GLOBAL_NP_FLOAT_PRECISION)
                )
        return tuple(results)

    def _eval_model_spin(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        spins: np.ndarray,
        fparam: np.ndarray | None,
        aparam: np.ndarray | None,
        request_defs: list[OutputVariableDef],
        charge_spin: np.ndarray | None = None,
    ) -> tuple[np.ndarray, ...]:
        if self.metadata.get("lower_input_kind") in {"graph", CANONICAL_LOWER_KIND}:
            # Native-spin (NeighborGraph route): no virtual atoms and no
            # extended/nlist ABI at all -- dispatch to the graph-native fast
            # path (mirrors _eval_model's dispatch to _eval_model_graph for
            # the non-spin case). charge_spin rides the conditional slot-13
            # tail (see NativeSpinEnergyModel.forward_lower_graph_exportable).
            return self._eval_model_graph_spin(
                coords,
                cells,
                atom_types,
                spins,
                fparam,
                aparam,
                request_defs,
                charge_spin=charge_spin,
            )

        model_inputs, mapping_t, nframes, natoms = self._prepare_inputs(
            coords, cells, atom_types, fparam, aparam, charge_spin
        )
        spin_t = torch.tensor(
            spins.reshape(nframes, natoms, 3), dtype=torch.float64, device=self._device
        )
        # Native spin belongs to the local owners of the edge schema. The
        # virtual-atom scheme extends it to ghost sites through the same mapping
        # used to fold the model's coordinate derivatives back to local atoms.
        if self.metadata.get("lower_input_kind") == "edge_vec":
            model_inputs = (*model_inputs[:6], spin_t, *model_inputs[6:])
        else:
            batch_idx = (
                torch.arange(nframes, dtype=torch.long, device=self._device)
                .unsqueeze(1)
                .expand_as(mapping_t)
            )
            ext_spin_t = spin_t[batch_idx, mapping_t]
            model_inputs = (*model_inputs[:2], ext_spin_t, *model_inputs[2:])
        if self._is_pt2:
            model_ret = self._pt2_runner(*model_inputs)
        else:
            model_ret = self.exported_module(*model_inputs)

        # Apply communicate_extended_output to map extended atoms → local atoms
        do_atomic_virial = any(
            x.category == OutputVariableCategory.DERV_C for x in request_defs
        )

        # Save pre-computed reduced virial: it includes both real and virtual
        # atom contributions.  communicate_extended_output would recompute it
        # from only the real-atom per-atom virial, losing the virtual part.
        saved_virial_redu = model_ret.get("energy_derv_c_redu")

        model_predict = communicate_extended_output(
            model_ret,
            self._model_output_def,
            mapping_t,
            do_atomic_virial=do_atomic_virial,
        )

        # Restore the correct reduced virial (includes virtual atom contribution)
        if saved_virial_redu is not None:
            model_predict["energy_derv_c_redu"] = saved_virial_redu

        # Translate internal keys to backend names and collect results
        results = []
        for odef in request_defs:
            if odef.name in model_predict:
                shape = self._get_output_shape(odef, nframes, natoms)
                if model_predict[odef.name] is not None:
                    out = model_predict[odef.name].detach().cpu().numpy().reshape(shape)
                else:
                    out = np.full(shape, np.nan, dtype=GLOBAL_NP_FLOAT_PRECISION)
                results.append(out)
            else:
                shape = self._get_output_shape(odef, nframes, natoms)
                results.append(
                    np.full(np.abs(shape), np.nan, dtype=GLOBAL_NP_FLOAT_PRECISION)
                )
        return tuple(results)

    def _eval_model_graph_spin(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        spins: np.ndarray,
        fparam: np.ndarray | None,
        aparam: np.ndarray | None,
        request_defs: list[OutputVariableDef],
        charge_spin: np.ndarray | None = None,
    ) -> tuple[np.ndarray, ...]:
        """Evaluate native-spin graph or compact canonical inputs.

        Spin belongs to the local node axis, so no ghost extension is needed.
        The shared input preparation places spin before the optional
        conditioning inputs of either schema: after the topology of the
        generic graph, or after the dual-CSR graph of the compact canonical
        ABI.
        Both forwards return local public outputs directly.
        """
        do_atomic_virial = any(
            x.category == OutputVariableCategory.DERV_C for x in request_defs
        )
        model_inputs, nframes, natoms = self._prepare_graph_inputs(
            coords,
            cells,
            atom_types,
            fparam,
            aparam,
            charge_spin,
            spins=spins,
            do_atomic_virial=do_atomic_virial,
        )
        if self._is_pt2:
            model_ret = self._pt2_runner(*model_inputs)
        else:
            model_ret = self.exported_module(*model_inputs)

        results = []
        for odef in request_defs:
            shape = self._get_output_shape(odef, nframes, natoms)
            gkey = _graph_spin_output_key(odef)
            val = model_ret.get(gkey) if gkey is not None else None
            if val is not None:
                results.append(val.detach().cpu().numpy().reshape(shape))
            else:
                results.append(
                    np.full(np.abs(shape), np.nan, dtype=GLOBAL_NP_FLOAT_PRECISION)
                )
        return tuple(results)

    def _eval_model_graph(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        fparam: np.ndarray | None,
        aparam: np.ndarray | None,
        request_defs: list[OutputVariableDef],
        charge_spin: np.ndarray | None = None,
    ) -> tuple[np.ndarray, ...]:
        """Evaluate generic graph or compact canonical inputs.

        Exported artifacts accept a dynamic edge axis, and the inputs of a
        model with a long-range module, the fields of every topology that the
        ``topologies`` metadata names, follow the graph inputs. Input
        preparation uses the artifact's geometry dtype and layout; both
        forwards return local public outputs without extended-atom
        communication.

        Whether this call needs the per-atom virial is read from the current
        ``request_defs`` alone; the graph of a DPA4C model may then omit the
        source CSR that only the per-atom virial reads.
        """
        do_atomic_virial = any(
            x.category == OutputVariableCategory.DERV_C for x in request_defs
        )
        model_inputs, nframes, natoms = self._prepare_graph_inputs(
            coords,
            cells,
            atom_types,
            fparam,
            aparam,
            charge_spin,
            do_atomic_virial=do_atomic_virial,
        )
        if self._is_pt2:
            model_ret = self._pt2_runner(*model_inputs)
        else:
            model_ret = self.exported_module(*model_inputs)

        results = []
        for odef in request_defs:
            shape = self._get_output_shape(odef, nframes, natoms)
            gkey = _GRAPH_CATEGORY_TO_KEY.get(odef.category)
            val = model_ret.get(gkey) if gkey is not None else None
            if val is not None:
                results.append(val.detach().cpu().numpy().reshape(shape))
            else:
                results.append(
                    np.full(np.abs(shape), np.nan, dtype=GLOBAL_NP_FLOAT_PRECISION)
                )
        return tuple(results)

    def _build_device_graph(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        *,
        canonical: bool,
        with_source_csr: bool = True,
    ) -> tuple["NeighborGraph | CanonicalGraph", torch.Tensor, int, int]:
        """Build the local graph of the frames on the model device.

        Parameters
        ----------
        coords
            Coordinates reshape-compatible with ``(nframes, natoms, 3)``.
        cells
            Cells reshape-compatible with ``(nframes, 9)``, or ``None`` for
            non-periodic frames.
        atom_types
            Atom types with shape ``(natoms,)`` or ``(nframes, natoms)``.
        canonical
            Whether the graph takes the compact canonical layout.
        with_source_csr
            Whether a compact canonical graph keeps its source CSR. Default
            ``True``; only a DPA4C caller that declines the per-atom virial
            passes ``False``.

        Returns
        -------
        graph
            The graph, with the edge vectors in the edge dtype of the artifact.
        atype
            Flat atom types with shape ``(nframes * natoms,)``.
        nframes
            Number of frames.
        natoms
            Number of atoms in every frame.
        """
        from deepmd.dpmodel.utils.neighbor_graph import (
            NeighborGraph,
        )
        from deepmd.pt_expt.utils.canonical_graph import (
            CanonicalGraph,
            canonical_graph_from_neighbor_graph,
        )

        nframes = coords.shape[0]
        if atom_types.ndim == 1:
            natoms = len(atom_types)
            atom_types = np.tile(atom_types, (nframes, 1))
        else:
            natoms = atom_types.shape[1]
        graph = self._build_eval_graph(
            coords.reshape(nframes, natoms, 3),
            atom_types,
            cells.reshape(nframes, 9) if cells is not None else None,
            self._device,
            canonical=canonical,
            with_source_csr=with_source_csr,
        )
        atype_t = torch.as_tensor(
            atom_types.reshape(-1), dtype=torch.int64, device=self._device
        )
        edge_dtype = (
            torch.float32
            if self.metadata.get("graph_edge_dtype") == "float32"
            else torch.float64
        )
        if not isinstance(graph, CanonicalGraph):
            # CPU builders return NumPy arrays; device builders return tensors.
            # All graph fields cross the model-device boundary together.
            n_node = torch.as_tensor(
                graph.n_node, dtype=torch.int64, device=self._device
            )
            graph = NeighborGraph(
                n_node=n_node,
                n_local=n_node,
                edge_index=torch.as_tensor(
                    graph.edge_index, dtype=torch.int64, device=self._device
                ),
                edge_vec=torch.as_tensor(
                    graph.edge_vec, dtype=edge_dtype, device=self._device
                ),
                edge_mask=torch.as_tensor(
                    graph.edge_mask, dtype=torch.bool, device=self._device
                ),
                destination_order=torch.as_tensor(
                    graph.destination_order, device=self._device
                ),
                destination_row_ptr=torch.as_tensor(
                    graph.destination_row_ptr, dtype=torch.int64, device=self._device
                ),
                source_order=torch.as_tensor(graph.source_order, device=self._device),
                source_row_ptr=torch.as_tensor(
                    graph.source_row_ptr, dtype=torch.int64, device=self._device
                ),
                destination_sorted=bool(graph.destination_sorted),
            )
            if canonical:
                graph = canonical_graph_from_neighbor_graph(graph)
        return graph, atype_t, nframes, natoms

    def _wants_source_csr(self, do_atomic_virial: bool) -> bool:
        """Whether the compact canonical graph keeps its source CSR.

        The export records in ``canonical_requires_source_csr`` whether the
        compiled lower reads the source CSR on every call. ``False`` means
        the lower reads it only for the per-atom virial, and that recorded
        capability — not the architecture — is what permits the placeholders.
        A missing field counts as required, so an artifact that predates the
        field always keeps the complete graph.

        The remaining gates narrow this first version to the short-range
        single-block case, including native spin: DPA1, generic graphs, long-range
        topologies, and further message-passing blocks all keep the complete
        graph.

        Parameters
        ----------
        do_atomic_virial
            Whether the current request asks for ``DERV_C``. Read from the
            request of this call only, never cached.

        Returns
        -------
        bool
            ``False`` only for a short-range single-block DPA4C
            compact graph whose export declines the source CSR and whose
            request asks for no per-atom virial.
        """
        return not (
            self.metadata.get("lower_input_kind") == CANONICAL_LOWER_KIND
            and self.metadata.get("canonical_requires_source_csr", True) is False
            and not do_atomic_virial
            and not self.metadata.get("topologies", ())
            and not self.metadata.get("has_message_passing", False)
        )

    def _prepare_graph_inputs(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        fparam: np.ndarray | None,
        aparam: np.ndarray | None,
        charge_spin: np.ndarray | None,
        *,
        spins: np.ndarray | None = None,
        do_atomic_virial: bool = True,
    ) -> tuple[tuple[torch.Tensor | None, ...], int, int]:
        """Pack local graph inputs according to the exported artifact's ABI.

        ``do_atomic_virial`` describes the current request only. A DPA4C
        compact canonical graph may omit its source CSR when no per-atom
        virial is requested; every other layout, and every caller that keeps
        the default, keeps the complete graph.
        """
        from deepmd.pt_expt.utils.canonical_graph import (
            BorderPlan,
            canonical_index_bytes,
            validate_reciprocal_canonical_graph,
        )

        canonical = self.metadata.get("lower_input_kind") == CANONICAL_LOWER_KIND
        graph, atype_t, nframes, natoms = self._build_device_graph(
            coords,
            cells,
            atom_types,
            canonical=canonical,
            with_source_csr=self._wants_source_csr(do_atomic_virial),
        )
        if canonical:
            # The fused DPA4C operators of several blocks read the reverse of
            # every edge.
            if self.metadata["canonical_requires_reciprocal"]:
                validate_reciprocal_canonical_graph(graph)
            if self.get_dim_fparam() > 0 or self.get_dim_aparam() > 0:
                raise NotImplementedError(
                    "compact canonical artifacts carry no fparam or aparam "
                    "input; a model requiring them must not be frozen with a "
                    "canonical lower kind."
                )
            model_inputs = (
                atype_t,
                graph.n_node,
                graph.n_local,
                canonical_index_bytes(graph.source),
                graph.edge_vec,
                graph.destination_row_ptr,
                graph.source_row_ptr,
                graph.source_order,
            )
        else:
            model_inputs = (
                atype_t,
                graph.n_node,
                graph.n_local,
                graph.edge_index,
                graph.edge_vec,
                graph.edge_mask,
                graph.destination_order,
                graph.destination_row_ptr,
                graph.source_order,
                graph.source_row_ptr,
            )
        if spins is not None:
            spin_t = torch.as_tensor(
                spins.reshape(nframes * natoms, 3),
                dtype=torch.float32 if canonical else torch.float64,
                device=self._device,
            )
            model_inputs = (*model_inputs, spin_t)
        if canonical:
            # A compressed model applies its condition to the constants of the
            # lower; any other reads it as the input after the moment.
            charge_spin_t = self._make_charge_spin_input(nframes, charge_spin)
            if charge_spin_t is not None:
                model_inputs = (*model_inputs, charge_spin_t)
        else:
            fparam_t, aparam_t = self._prepare_optional_lower_inputs(
                fparam, aparam, nframes, natoms, self._device
            )
            if aparam_t is not None:
                # Graph inputs flatten frame and atom axes into one node axis.
                aparam_t = aparam_t.reshape(nframes * natoms, -1)
            model_inputs = (
                *model_inputs,
                fparam_t,
                aparam_t,
                self._make_charge_spin_input(nframes, charge_spin),
            )
        topology_names = self.metadata.get("topologies", ())
        if topology_names:
            box_input = cells.reshape(nframes, 9) if cells is not None else None
            model_inputs = (
                *model_inputs,
                *self._long_range_inputs(
                    topology_names,
                    coords.reshape(nframes * natoms, 3),
                    box_input,
                    atype_t,
                    graph.n_node,
                    canonical,
                    graph.edge_vec.dtype,
                    self._device,
                ),
            )
        # A model with further message-passing blocks reads the border plan
        # in its compact lower and in the graph lower of a native-spin model.
        reads_border = self.metadata.get("has_message_passing", False) and (
            canonical or spins is not None
        )
        if reads_border:
            # Frames held whole carry no halo nodes, so the border plan of a
            # model with further message-passing blocks has no swaps. The
            # inputs of a long-range module, which the compact lower reads
            # first, hold the communicator already.
            border = BorderPlan.single_domain(self._device)
            model_inputs = (
                *model_inputs,
                *(() if topology_names else (border.communicator,)),
                border.send_nodes,
                border.swaps,
            )
        return model_inputs, nframes, natoms

    def _long_range_inputs(
        self,
        topology_names: tuple[str, ...],
        coord: np.ndarray,
        box_input: np.ndarray | None,
        atype: torch.Tensor,
        n_node: torch.Tensor,
        canonical: bool,
        edge_dtype: torch.dtype,
        device: "torch.device",
    ) -> tuple[torch.Tensor | None, ...]:
        """Inputs that the lower of a model with a long-range module reads after the graph.

        The compact lower reads the positions and the cells of the frames, and
        the zero communicator of frames held whole; a module that serves no
        periodic system takes no cell, and the zero cell that marks a
        non-periodic frame is never one a caller passes. The graph lower reads
        the fields of the topologies, built with the ``topology_params`` of
        the archive, or those of the live model of a checkpoint.
        """
        nframes = n_node.shape[0]
        if canonical:
            if PME_MESH not in topology_names:
                check_complete_frames(box_input)
            elif box_input is not None:
                check_periodic_cells(box_input)
            box_t = (
                torch.zeros(nframes, 9, dtype=torch.float64, device="cpu")
                if box_input is None
                else torch.as_tensor(
                    np.asarray(box_input, dtype=np.float64).reshape(nframes, 9)
                )
            )
            return (
                torch.as_tensor(coord, dtype=torch.float64, device=device),
                torch.zeros(1, dtype=torch.int64, device="cpu"),
                box_t,
            )
        # Padding slots of a mixed-type batch are no atoms and join no pair.
        # The cell is torch like the coordinates: the topologies it
        # namespaces feed the torch graph lower directly (a numpy cell would
        # produce numpy leaves).
        box_t = (
            torch.as_tensor(
                np.asarray(box_input).reshape(nframes, 3, 3),
                dtype=edge_dtype,
                device=device,
            )
            if box_input is not None
            else None
        )
        topologies = build_topologies(
            topology_names,
            torch.as_tensor(coord, dtype=edge_dtype, device=device),
            n_node,
            box_t,
            node_mask=atype >= 0,
            atype=atype,
            pair_excl=self._model_pair_excl(),
            topology_params=self.metadata.get("topology_params"),
        )
        return flatten_topologies(topologies)

    def _build_eval_graph(
        self,
        coord_input: np.ndarray,
        atom_types: np.ndarray,
        box_input: np.ndarray | None,
        device: "torch.device",
        *,
        canonical: bool = False,
        with_source_csr: bool = True,
    ) -> "NeighborGraph | CanonicalGraph":
        """Build the local graph for the artifact's input layout.

        Dispatches on ``self._neighbor_graph_method``: ``auto`` is resolved
        call-time via
        :func:`~deepmd.pt_expt.utils.graph_builder.resolve_auto_graph_builder`
        using the batch frame count (vesin only when ``nf == 1``);
        ``dense``/``ase`` run backend-agnostic (numpy), ``cell`` runs its
        threaded search on the CPU, and ``vesin``/``nv`` run on the requested
        device (torch, O(N)). All backends emit the SAME neighbor set
        (carry-all, sel-free), so the selection is a pure performance choice
        and results are unchanged. The result is canonicalized to the
        destination-major graph-form ``.pt2`` ABI after construction; the
        caller transfers its fields to the model device. Vesin emits the
        compact canonical layout directly when ``canonical`` asks for it and no
        pair exclusions are needed; only that direct branch honours
        ``with_source_csr``, and every fallback keeps the complete graph.
        """
        # A caller may pass broadcast views, whose zero strides survive the
        # zero-copy conversion to torch; the Warp neighbor search on the
        # device rejects arrays whose inner strides are not contiguous.
        coord_input = np.ascontiguousarray(coord_input)
        if box_input is not None:
            box_input = np.ascontiguousarray(box_input)
        method = self._neighbor_graph_method
        if method == "auto":
            coord_arr = np.asarray(coord_input)
            nf = int(coord_arr.shape[0]) if coord_arr.ndim >= 2 else 1
            method = self._resolve_neighbor_graph_method("auto", self._device, nf=nf)
        # Model-level ``pair_exclude_types`` is a graph-BUILD transform
        # (decision #18): apply it here so the exported ``.pt2`` lower consumes a
        # pre-excluded ``edge_mask`` and never re-applies it (mirrors the C++
        # ``applyPairExclusion`` and the eager dpmodel/pt_expt build path).
        pair_excl = self._model_pair_excl()
        builder_device = torch.device("cpu") if method == "cell" else device
        # The fused builder writes the whole destination-major payload from one
        # search. It applies only where nothing has to be filtered or masked
        # afterwards, because it has no stage in which to do so, and only for
        # the frozen artifact this class feeds: its displacements come from the
        # search rather than from a differentiable recomputation.
        if (
            method == "cell"
            and pair_excl is None
            and np.asarray(coord_input).shape[0] == 1
            and not (np.asarray(atom_types) < 0).any()
        ):
            from deepmd.pt_expt.utils.cell_graph_builder import (
                build_neighbor_graph_fused,
            )

            edge_dtype = (
                torch.float32
                if self.metadata.get("graph_edge_dtype") == "float32"
                else torch.float64
            )
            return build_neighbor_graph_fused(
                torch.as_tensor(
                    np.asarray(coord_input).reshape(-1, 3),
                    dtype=torch.float64,
                    device=builder_device,
                ),
                torch.as_tensor(
                    np.asarray(atom_types).reshape(-1),
                    dtype=torch.int64,
                    device=builder_device,
                ),
                torch.as_tensor(
                    np.asarray(box_input).reshape(3, 3),
                    dtype=torch.float64,
                    device=builder_device,
                )
                if box_input is not None
                else None,
                self._rcut,
                edge_dtype=edge_dtype,
            )
        if method == "dense":
            from deepmd.dpmodel.utils.neighbor_graph import (
                build_neighbor_graph,
            )

            return build_neighbor_graph(
                coord_input,
                atom_types,
                box_input,
                self._rcut,
                canonicalize=True,
                pair_excl=pair_excl,
            )
        if method == "ase":
            from deepmd.dpmodel.utils.neighbor_graph import (
                build_neighbor_graph_ase,
            )

            return build_neighbor_graph_ase(
                coord_input,
                atom_types,
                box_input,
                self._rcut,
                canonicalize=True,
                pair_excl=pair_excl,
            )
        if method in ("cell", "vesin", "nv"):
            cc = torch.as_tensor(
                coord_input, dtype=torch.float64, device=builder_device
            )
            aa = torch.as_tensor(
                np.asarray(atom_types), dtype=torch.int64, device=builder_device
            )
            bb = (
                torch.as_tensor(box_input, dtype=torch.float64, device=builder_device)
                if box_input is not None
                else None
            )
            if method == "cell":
                from deepmd.pt_expt.utils.cell_graph_builder import (
                    build_neighbor_graph_cell,
                )

                return build_neighbor_graph_cell(
                    cc,
                    aa,
                    bb,
                    self._rcut,
                    canonicalize=True,
                    pair_excl=pair_excl,
                )
            if method == "vesin":
                from deepmd.pt_expt.utils.vesin_graph_builder import (
                    build_canonical_graph_vesin,
                    build_neighbor_graph_vesin,
                )

                if pair_excl is None and canonical:
                    return build_canonical_graph_vesin(
                        cc,
                        bb.reshape(-1, 3, 3) if bb is not None else None,
                        self._rcut,
                        self._vesin_search,
                        node_mask=aa >= 0
                        if (np.asarray(atom_types) < 0).any()
                        else None,
                        with_source_csr=with_source_csr,
                    )
                return build_neighbor_graph_vesin(
                    cc,
                    aa,
                    bb,
                    self._rcut,
                    canonicalize=True,
                    pair_excl=pair_excl,
                    search=self._vesin_search,
                )
            from deepmd.pt_expt.utils.nv_graph_builder import (
                build_neighbor_graph_nv,
            )

            return build_neighbor_graph_nv(
                cc,
                aa,
                bb,
                self._rcut,
                canonicalize=True,
                pair_excl=pair_excl,
            )
        raise ValueError(
            f"unknown neighbor_graph_method {method!r}; "
            "use 'auto', 'dense', 'ase', 'cell', 'vesin', or 'nv'"
        )

    def _model_pair_excl(self) -> "PairExcludeMask | None":
        """Model-level ``pair_exclude_types`` as a ``PairExcludeMask`` (or None).

        Graph and nlist feeders apply these exclusions at build time: their
        exported lowers consume pre-excluded inputs. PT ``edge_vec`` artifacts
        instead retain descriptor-owned exclusion inside the compiled math.
        Reads the excluded pairs from the loaded dpmodel (if any) or the
        ``pair_exclude_types`` field in ``metadata.json``, and returns a fresh
        NumPy-backed mask.

        A numpy ``type_mask`` converts cleanly onto whichever namespace/device the
        builder's ``atype`` uses (dense/ase pass numpy; cell/vesin/nv pass torch).
        The dpmodel's own ``pair_excl`` is NOT reused: as a pt_expt module
        attribute its ``type_mask`` is a torch (possibly CUDA) buffer, which
        cannot convert to a numpy ``atype`` on the dense/ase build path.

        Returns
        -------
        PairExcludeMask | None
            The exclusion mask, or ``None`` when the model excludes no pairs.
        """
        from deepmd.dpmodel.utils.exclude_mask import (
            PairExcludeMask,
        )

        if self._dpmodel is not None:
            pe = self._dpmodel.atomic_model.pair_excl
            pet = pe.get_exclude_types() if pe is not None else []
        else:
            pet = self.metadata.get("pair_exclude_types", [])
        if not pet:
            return None
        return PairExcludeMask(len(self._type_map), [tuple(p) for p in pet])

    def _get_output_shape(
        self, odef: OutputVariableDef, nframes: int, natoms: int
    ) -> list[int]:
        if odef.category == OutputVariableCategory.DERV_C_REDU:
            # virial
            return [nframes, *odef.shape[:-1], 9]
        elif odef.category == OutputVariableCategory.REDU:
            # energy
            return [nframes, *odef.shape, 1]
        elif odef.category == OutputVariableCategory.DERV_C:
            # atom_virial
            return [nframes, *odef.shape[:-1], natoms, 9]
        elif odef.category == OutputVariableCategory.DERV_R:
            # force
            return [nframes, *odef.shape[:-1], natoms, 3]
        elif odef.category == OutputVariableCategory.OUT:
            # atom_energy, atom_tensor
            return [nframes, natoms, *odef.shape, 1]
        elif odef.category == OutputVariableCategory.DERV_R_DERV_R:
            # hessian
            return [nframes, 3 * natoms, 3 * natoms]
        else:
            raise RuntimeError("unknown category")

    def get_model_def_script(self) -> dict:
        """Get model definition script (training config)."""
        return self._model_def_script

    def get_model_size(self) -> dict[str, int]:
        """Count unique parameters in the selected branch, excluding buffers."""
        self._require_dpmodel("get_model_size")
        parameters = dict(self._dpmodel.named_parameters())
        return {
            "descriptor": sum(
                value.numel()
                for name, value in parameters.items()
                if "descriptor" in name
            ),
            "fitting-net": sum(
                value.numel() for name, value in parameters.items() if "fitting" in name
            ),
            "total": sum(value.numel() for value in parameters.values()),
        }

    def get_observed_types(self) -> dict:
        """Read selected-branch metadata, falling back to the model's bias mask."""
        from deepmd.utils.econf_embd import (
            sort_element_type,
        )

        params = self._model_def_script
        if "model_dict" in params:
            params = params["model_dict"][self._selected_head]
        observed = params.get("info", {}).get("observed_type")
        if observed is None:
            self._require_dpmodel("get_observed_types")
            observed = sort_element_type(self._dpmodel.get_observed_type_list())
        return {"type_num": len(observed), "observed_type": observed}

    def serialize(self) -> dict[str, Any]:
        if hasattr(self, "_dpmodel"):
            self._require_dpmodel("serialize")
            if self.model_path.endswith(".pt"):
                return self._dpmodel.serialize()
        from deepmd.pt_expt.utils.serialization import (
            serialize_from_file,
        )

        data = serialize_from_file(self.model_path)
        return data["model"] if isinstance(data, dict) and "model" in data else data

    def get_model(self) -> torch.nn.Module:
        """Get the exported model module.

        Returns
        -------
        torch.nn.Module
            The exported model module.
        """
        return self.exported_module

    def _is_spin_model(self) -> bool:
        """Check if the underlying model is a SpinModel.

        Primary path: the :attr:`_is_spin` attribute set by the loaders
        — this works for both ``model.json`` and metadata-only archives
        (a spin ``.pt2`` carries ``is_spin=true`` in its metadata).

        Legacy path: ``isinstance(_dpmodel, SpinModel)`` — retained for
        tests that construct a non-spin archive and then swap
        :attr:`_dpmodel` to a :class:`SpinModel` instance after load.
        """
        if self._is_spin:
            return True
        if self._dpmodel is None:
            return False
        from deepmd.dpmodel.model.spin_model import (
            SpinModel,
        )

        return isinstance(self._dpmodel, SpinModel)

    def _require_dpmodel(self, feature: str) -> None:
        """Guard for features that need a deserialised dpmodel instance.

        ``eval_descriptor`` / ``eval_typeebd`` / ``eval_fitting_last_layer``
        introspect the dpmodel's internal sub-modules and ``eval_embedding``
        evaluates it, which requires ``model.json`` to have been present at
        load time.  Archives shipped without ``model.json`` (metadata-only
        mode) can still run the main ``eval`` inference path but cannot
        expose these features.
        """
        if self._dpmodel is None:
            raise NotImplementedError(
                f"{feature} requires the dpmodel instance, which is only "
                "available when the .pt2 / .pte archive contains "
                "'model.json'. The loaded archive is metadata-only; evaluate "
                "the training checkpoint of the model, or an archive frozen "
                "with `dp --pt-expt freeze`, which stores 'model.json'."
            )

    def eval_typeebd(self) -> np.ndarray:
        """Evaluate type embedding.

        Returns
        -------
        np.ndarray
            Type embedding array of shape ``(ntypes, tebd_dim)``.

        Raises
        ------
        KeyError
            If the model has no type embedding networks.
        NotImplementedError
            If the archive was loaded in metadata-only mode.
        """
        self._require_dpmodel("eval_typeebd")

        from deepmd.dpmodel.utils.type_embed import TypeEmbedNet as TypeEmbedNetDP
        from deepmd.pt_expt.model.spin_model import (
            SpinModel,
        )

        model = self._dpmodel
        if isinstance(model, SpinModel):
            # Virtual-atom wrapper: type-embed nets live on the backbone.
            # Native-spin models ARE the model (is-a); no unwrap.
            model = model.backbone_model
        out = []
        for mm in model.modules():
            if isinstance(mm, TypeEmbedNetDP):
                out.append(mm())
        if not out:
            raise KeyError("The model has no type embedding networks.")
        typeebd = torch.cat(out, dim=1)
        return typeebd.detach().cpu().numpy()

    def eval_descriptor(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        fparam: np.ndarray | None = None,
        aparam: np.ndarray | None = None,
        charge_spin: np.ndarray | None = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Evaluate descriptor.

        Parameters
        ----------
        coords
            Coordinates, shape ``(nframes, natoms, 3)``.
        cells
            Cell vectors, shape ``(nframes, 3, 3)`` or ``None``.
        atom_types
            Atom types, shape ``(natoms,)`` or ``(nframes, natoms)``.
        fparam
            Frame parameters, optional.
        aparam
            Atom parameters, optional.
        charge_spin
            Optional frame-level charge and spin conditioning.
        **kwargs
            Additional backend-compatible evaluation options.

        Returns
        -------
        np.ndarray
            Descriptor output, shape ``(nframes, nloc, dim_descrpt)``.
        """
        self._require_dpmodel("eval_descriptor")

        coords = np.array(coords)
        atom_types = np.array(atom_types, dtype=np.int32)
        if cells is not None:
            cells = np.array(cells)
        if self._is_spin_model():
            raise NotImplementedError(
                "eval_descriptor is not supported for spin models."
            )
        dp_am = self._dpmodel.get_dp_atomic_model()
        if dp_am is None:
            raise NotImplementedError(
                "eval_descriptor is not supported for this model type "
                f"({type(self._dpmodel).__name__})."
            )
        nframes = coords.shape[0]
        natoms = len(atom_types) if len(atom_types.shape) == 1 else atom_types.shape[1]
        # Canonicalize shared parameter shorthands before _prepare_nlist_inputs
        # forwards them to _prepare_optional_lower_inputs, which reshapes to
        # full frame-major shapes.
        fparam, aparam = _standardize_fparam_aparam(
            fparam,
            aparam,
            nframes,
            natoms,
            self.get_dim_fparam(),
            self.get_dim_aparam(),
        )
        (
            ext_coord_t,
            ext_atype_t,
            nlist_t,
            mapping_t,
            fparam_t,
            _aparam_t,
            _lower_charge_spin_t,
            nframes,
            _natoms,
        ) = self._prepare_nlist_inputs(
            coords, cells, atom_types, fparam, aparam, charge_spin
        )
        # The deserialized descriptor owns its conditioning state separately
        # from the compiled lower prepared above.
        charge_spin_t = self._make_dpmodel_charge_spin_input(nframes, charge_spin)
        with torch.no_grad():
            descriptor, *_ = dp_am.descriptor(
                ext_coord_t,
                ext_atype_t,
                nlist_t,
                mapping=mapping_t,
                charge_spin=charge_spin_t if dp_am.has_chg_spin_ebd() else None,
            )
        return descriptor.detach().cpu().numpy()

    def eval_fitting_last_layer(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        fparam: np.ndarray | None = None,
        aparam: np.ndarray | None = None,
        charge_spin: np.ndarray | None = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Evaluate the last hidden layer of the fitting network.

        Parameters
        ----------
        coords
            Coordinates, shape ``(nframes, natoms, 3)``.
        cells
            Cell vectors, shape ``(nframes, 3, 3)`` or ``None``.
        atom_types
            Atom types, shape ``(natoms,)`` or ``(nframes, natoms)``.
        fparam
            Frame parameters, optional.
        aparam
            Atom parameters, optional.
        charge_spin
            Optional frame-level charge and spin conditioning.
        **kwargs
            Additional backend-compatible evaluation options.

        Returns
        -------
        np.ndarray
            Middle-layer output, shape ``(nframes, nloc, neuron[-1])``.
        """
        self._require_dpmodel("eval_fitting_last_layer")

        coords = np.array(coords)
        atom_types = np.array(atom_types, dtype=np.int32)
        if cells is not None:
            cells = np.array(cells)
        if self._is_spin_model():
            raise NotImplementedError(
                "eval_fitting_last_layer is not supported for spin models."
            )
        dp_am = self._dpmodel.get_dp_atomic_model()
        if dp_am is None:
            raise NotImplementedError(
                "eval_fitting_last_layer is not supported for this model type "
                f"({type(self._dpmodel).__name__})."
            )
        nframes = coords.shape[0]
        natoms = len(atom_types) if len(atom_types.shape) == 1 else atom_types.shape[1]
        # Canonicalize shared parameter shorthands before _prepare_nlist_inputs
        # forwards them to _prepare_optional_lower_inputs, which reshapes to
        # full frame-major shapes.
        fparam, aparam = _standardize_fparam_aparam(
            fparam,
            aparam,
            nframes,
            natoms,
            self.get_dim_fparam(),
            self.get_dim_aparam(),
        )
        (
            ext_coord_t,
            ext_atype_t,
            nlist_t,
            mapping_t,
            fparam_t,
            aparam_t,
            _lower_charge_spin_t,
            nframes,
            natoms,
        ) = self._prepare_nlist_inputs(
            coords, cells, atom_types, fparam, aparam, charge_spin
        )
        # The deserialized descriptor owns its conditioning state separately
        # from the compiled lower prepared above.
        charge_spin_t = self._make_dpmodel_charge_spin_input(nframes, charge_spin)
        with torch.no_grad():
            descriptor, rot_mat, g2, h2, _sw = dp_am.descriptor(
                ext_coord_t,
                ext_atype_t,
                nlist_t,
                mapping=mapping_t,
                charge_spin=charge_spin_t if dp_am.has_chg_spin_ebd() else None,
            )
            atype = ext_atype_t[:, :natoms]
            fitting_net = dp_am.fitting_net
            fitting_net.set_return_middle_output(True)
            try:
                ret = fitting_net(
                    descriptor,
                    atype,
                    gr=rot_mat,
                    g2=g2,
                    h2=h2,
                    fparam=fparam_t,
                    aparam=aparam_t,
                )
            finally:
                fitting_net.set_return_middle_output(False)
        return ret["middle_output"].detach().cpu().numpy()

    def eval_embedding(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        fparam: np.ndarray | None = None,
        aparam: np.ndarray | None = None,
        charge_spin: np.ndarray | None = None,
        dtype: str = "fp32",
        **kwargs: Any,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate the descriptor, atomic feature, and structural feature.

        A single forward on the neighbor graph produces all three embeddings
        without any force or virial autograd. The descriptor is the per-atom
        local-environment representation; the atomic feature is the activation
        after the last fitting hidden layer; the structural feature is the
        masked atom-sum of the atomic feature, a whole-structure summary.

        Parameters
        ----------
        coords
            Coordinates, shape ``(nframes, natoms, 3)``.
        cells
            Cell vectors, shape ``(nframes, 3, 3)`` or ``None``.
        atom_types
            Atom types, shape ``(natoms,)`` or ``(nframes, natoms)``.
        fparam
            Frame parameters, optional.
        aparam
            Atom parameters, optional.
        charge_spin
            Frame-level charge and spin multiplicity, one pair per frame with
            shape ``(nframes, 2)``, or ``None`` for the default condition of
            the model. A compressed model serves one condition at a time, so
            all frames of a call share it.
        dtype
            Output dtype: ``"fp32"``, ``"fp64"``, or ``"native"``.
        **kwargs
            Additional backend-compatible evaluation options.

        Returns
        -------
        descriptor
            The per-atom descriptor, shape ``(nframes, natoms, dim_descriptor)``.
        atomic_feature
            The per-atom last hidden activation, shape
            ``(nframes, natoms, dim_hidden)``.
        structural_feature
            The per-structure pooled feature, shape ``(nframes, dim_hidden)``.

        Raises
        ------
        NotImplementedError
            If the model is a spin model, the archive is metadata-only, or
            the model is not evaluated on the neighbor graph.
        ValueError
            If ``dtype`` is not one of the supported values, or if the model
            cannot serve the requested ``charge_spin``.
        """
        if self._is_spin_model():
            raise NotImplementedError(
                "eval_embedding is not supported for spin models."
            )
        self._require_dpmodel("eval_embedding")
        if not (
            self._dpmodel.mixed_types()
            and self._dpmodel.atomic_model.uses_graph_lower()
        ):
            raise NotImplementedError(
                "eval_embedding evaluates the neighbor-graph forward, which "
                f"this model ({type(self._dpmodel).__name__}) does not support."
            )
        if dtype not in ("fp32", "fp64", "native"):
            raise ValueError("dtype must be one of 'fp32', 'fp64', or 'native'.")
        atom_types = np.array(atom_types, dtype=np.int32)
        coords = np.array(coords)
        if cells is not None:
            cells = np.array(cells)
        natoms, numb_test = self._get_natoms_and_nframes(
            coords, atom_types, len(atom_types.shape) > 1
        )
        # Normalize shared parameter shorthands before auto batching so every
        # batch receives frame-major arrays rather than shared shorthand.
        fparam, aparam = _standardize_fparam_aparam(
            fparam,
            aparam,
            numb_test,
            natoms,
            self.get_dim_fparam(),
            self.get_dim_aparam(),
        )
        # Validate the whole request before batching can split distinct states.
        self._folded_charge_state(charge_spin)
        return self._eval_func(self._eval_embedding, numb_test, natoms)(
            coords, cells, atom_types, fparam, aparam, charge_spin, dtype
        )

    def _eval_embedding(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        fparam: np.ndarray | None,
        aparam: np.ndarray | None,
        charge_spin: np.ndarray | None,
        dtype: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate the embeddings of one batch of frames, see :meth:`eval_embedding`."""
        graph, atype_t, nframes, natoms = self._build_device_graph(
            coords, cells, atom_types, canonical=False
        )
        fparam_t, aparam_t = self._prepare_optional_lower_inputs(
            fparam, aparam, nframes, natoms, self._device
        )
        if aparam_t is not None:
            # Graph inputs flatten frame and atom axes into one node axis.
            aparam_t = aparam_t.reshape(nframes * natoms, self.get_dim_aparam())
        charge_spin_t = self._make_dpmodel_charge_spin_input(nframes, charge_spin)
        with torch.no_grad():
            ret = self._dpmodel.atomic_model.forward_common_embedding_graph(
                graph,
                atype_t,
                fparam=fparam_t,
                aparam=aparam_t,
                charge_spin=charge_spin_t,
            )

        def emit(value: torch.Tensor, shape: tuple[int, ...]) -> np.ndarray:
            # The cast precedes the device transfer, which then moves the
            # emitted precision only.
            if dtype != "native":
                value = value.to(torch.float32 if dtype == "fp32" else torch.float64)
            return value.cpu().numpy().reshape(shape)

        return (
            emit(ret["descriptor"], (nframes, natoms, ret["descriptor"].shape[-1])),
            emit(
                ret["atomic_feature"],
                (nframes, natoms, ret["atomic_feature"].shape[-1]),
            ),
            emit(
                ret["structural_feature"],
                (nframes, ret["structural_feature"].shape[-1]),
            ),
        )
