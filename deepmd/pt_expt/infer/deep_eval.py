# SPDX-License-Identifier: LGPL-3.0-or-later
"""Inference and feature extraction with exportable PyTorch models."""

import warnings
from contextlib import (
    nullcontext,
)
from functools import (
    cached_property,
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
    ModelOutputDef,
    OutputVariableDef,
)
from deepmd.infer.deep_dipole import (
    DeepDipole,
)
from deepmd.infer.deep_dos import (
    DeepDOS,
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
    charge_states_per_frame,
    single_charge_state,
)
from deepmd.pt_expt.infer.graph_eval import (
    GraphEvaluator,
)
from deepmd.pt_expt.utils.canonical_graph import (
    CANONICAL_LOWER_KIND,
)

if TYPE_CHECKING:
    import ase.neighborlist

    from deepmd.infer.deep_eval import DeepEval as DeepEvalWrapper
    from deepmd.pt_expt.infer.graph_session import (
        GraphSession,
    )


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


class DeepEval(GraphEvaluator):
    """PyTorch Exportable backend implementation of DeepEval.

    Evaluates training checkpoints and frozen archives with model-specific
    graph or extended-coordinate inputs.

    Parameters
    ----------
    model_file : Path
        The name of a .pt, .pte or .pt2 model file.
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
        model_file: str | torch.nn.Module,
        output_def: ModelOutputDef,
        *args: Any,
        auto_batch_size: bool | int | AutoBatchSize = True,
        neighbor_list: Optional["ase.neighborlist.NewPrimitiveNeighborList"] = None,
        nlist_backend: str = "auto",
        neighbor_graph_method: str = "auto",
        neighbor_skin: float = 0.0,
        **kwargs: Any,
    ) -> None:
        self.output_def = output_def
        self.neighbor_list = neighbor_list
        self._load_model(model_file, kwargs.get("head"), kwargs.get("device"))
        _warn_legacy_edge_vec(self.metadata)
        self._setup_neighbors(nlist_backend, neighbor_graph_method, neighbor_skin)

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
        if self._model is not None:
            return self._model.get_dim_fparam()
        return int(self.metadata["dim_fparam"])

    def has_default_fparam(self) -> bool:
        """Check if the model has default frame parameters."""
        if self._model is not None:
            return bool(self._model.has_default_fparam())
        return bool(self.metadata.get("has_default_fparam", False))

    def get_dim_aparam(self) -> int:
        """Get the number (dimension) of atomic parameters of this DP."""
        if self._model is not None:
            return self._model.get_dim_aparam()
        return int(self.metadata["dim_aparam"])

    def has_chg_spin_ebd(self) -> bool:
        """Check whether the model uses a dedicated charge_spin input."""
        if self._model is not None:
            return bool(self._model.has_chg_spin_ebd())
        return bool(self.metadata.get("has_chg_spin_ebd", self.get_dim_chg_spin() > 0))

    def has_default_chg_spin(self) -> bool:
        """Check whether the model has a default charge_spin fallback.

        ``has_default_chg_spin`` was merged into ``get_default_chg_spin`` on
        the live-model interfaces; this DeepEval wrapper method is kept for
        API stability and computes the predicate directly.
        """
        if self._model is not None:
            return self._model.get_default_chg_spin() is not None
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
        if self._model is not None:
            return self._model.get_dim_chg_spin()
        return int(self.metadata.get("dim_chg_spin", 0))

    def _no_runtime_condition_reason(self) -> str:
        """Describe why an explicit electronic state cannot reach the loaded model."""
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
        """Rebuild frozen constants only when their shared electronic state changes.

        The captured forward owns pointers to the folded tables. A state change
        invalidates that capture before replacing the tables in place.
        """
        state = self._folded_charge_state(charge_spin)
        if state is not None:
            if self._session is not None and self._charge_state_fold.current != state:
                self._session.invalidate()
            self._charge_state_fold.apply(state)

    def _apply_dpmodel_charge_state(self, charge_spin: np.ndarray | None) -> None:
        """Rebuild the independent tables of the model used for introspection."""
        state = self._folded_charge_state(charge_spin)
        if state is None or state == self._dpmodel_charge_state:
            return
        learned, _ = self._dpmodel.atomic_model.fused_decomposition()
        learned.descriptor.apply_charge_state(state)
        self._dpmodel_charge_state = state

    def _folded_charge_state(
        self, charge_spin: np.ndarray | None
    ) -> tuple[float, ...] | None:
        """Resolve one state per set of folded tables, including the archive default."""
        fold = self._charge_state_fold
        if fold is None:
            if charge_spin is not None and self.get_dim_chg_spin() == 0:
                raise ValueError(
                    f"charge_spin was given, but {self._no_runtime_condition_reason()}"
                )
            return None
        if charge_spin is None:
            charge_spin = self.metadata["default_chg_spin"]
        return fold.resolve(charge_spin)

    def _make_charge_spin_input(
        self,
        nframes: int,
        charge_spin: np.ndarray | None = None,
        *,
        session: "GraphSession | None" = None,
    ) -> torch.Tensor | None:
        """Apply a folded condition or construct the forward input for this batch."""
        self._apply_charge_state(charge_spin)
        width = self.get_dim_chg_spin()
        if width and session is not None:
            return session.condition(
                nframes,
                charge_spin
                if charge_spin is not None
                else self.metadata.get("default_chg_spin"),
                lambda: self._charge_spin_tensor(nframes, charge_spin, width),
            )
        return self._charge_spin_tensor(nframes, charge_spin, width)

    def _make_dpmodel_charge_spin_input(
        self, nframes: int, charge_spin: np.ndarray | None = None
    ) -> torch.Tensor | None:
        """Apply the conditioning contract of the deserialized model."""
        self._apply_dpmodel_charge_state(charge_spin)
        return self._charge_spin_tensor(
            nframes, charge_spin, self._dpmodel.get_dim_chg_spin()
        )

    def _charge_spin_tensor(
        self, nframes: int, charge_spin: np.ndarray | None, dim_chg_spin: int
    ) -> torch.Tensor | None:
        """Broadcast a validated explicit or default condition to all frames."""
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
        if self._model is not None:
            model_output_type = self._model.model_output_type()
            var_name = self._model.get_var_name()
        else:
            # Metadata-only mode: derive the output-type set from the
            # fitting_output_defs names.  `model_output_type()` on a
            # dpmodel is the same set — just the base output names, not
            # their derived `*_redu` / `*_derv_*` twins.
            model_output_type = [
                d.name for d in self._model_output_def.def_outp.get_data().values()
            ]
            var_name = None
        if var_name is not None and var_name in model_output_type:
            return DeepProperty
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
        else:
            raise RuntimeError("Unknown model type")

    def get_sel_type(self) -> list[int]:
        """Get the selected atom types of this model.

        Only atoms with selected atom types have atomic contribution
        to the result of the model.
        If returning an empty list, all atom types are selected.
        """
        if self._model is not None:
            return self._model.get_sel_type()
        # Metadata-only mode: read the `sel_type` field populated by
        # `_collect_metadata`.  Missing field → `[]` (every type
        # selected), matching the dpmodel default for energy models.
        return [int(t) for t in self.metadata.get("sel_type", [])]

    def get_numb_dos(self) -> int:
        """Get the number of DOS."""
        if self._model is not None:
            return int(self._model.get_numb_dos())
        # Metadata-only mode: the width is the shape of the ``dos`` output.
        out_defs = self._model_output_def.get_data()
        if "dos" in out_defs:
            return int(out_defs["dos"].shape[0])
        return 0

    def get_var_name(self) -> str:
        """Get the name of the property (property models only)."""
        if self._model is not None and self._model.get_var_name() is not None:
            return self._model.get_var_name()
        raise NotImplementedError(
            "get_var_name is only available for property models with the "
            "reconstructed dpmodel (not in metadata-only mode)."
        )

    def get_task_dim(self) -> int:
        """Get the output dimension of the property (property models only)."""
        if self._model is not None:
            return self._model.get_task_dim()
        raise NotImplementedError(
            "get_task_dim is only available for property models with the "
            "reconstructed dpmodel (not in metadata-only mode)."
        )

    def get_intensive(self) -> bool:
        """Whether the property is intensive (property models only)."""
        if self._model is not None:
            return self._model.get_intensive()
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

    def get_supports_hessian(self) -> bool:
        """Only live energy models with coordinate gradients can differentiate forces."""
        return (
            self.eager
            and self.model_type is DeepPot
            and self._model.do_grad_r("energy")
        )

    @cached_property
    def _compiled_hessian_model(self) -> torch.nn.Module:
        """Share the selected live weights and cache traces across Hessian requests."""
        from deepmd.pt.utils.compile_compat import (
            check_compile_torch_version,
        )
        from deepmd.pt_expt.execution.model import (
            CompiledModel,
        )

        check_compile_torch_version()
        return CompiledModel(self._model, compile_eval=True).eval()

    def get_use_spin(self) -> list[bool]:
        """Get the per-type spin usage of this model."""
        if not self._is_spin:
            return []
        if self._model is not None:
            return self._model.spin.use_spin.tolist()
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
        hessian: bool = False,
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
        hessian
            Include the coordinate Hessian of the live energy model.
        **kwargs
            Other parameters

        Returns
        -------
        output_dict : dict
            The output of the evaluation. The keys are the names of the output
            variables, and the values are the corresponding output arrays.
        """
        coords, cells, atom_types, fparam, aparam, numb_test, natoms = (
            self._batch_inputs(coords, cells, atom_types, fparam, aparam)
        )
        request_defs = self._get_request_defs(atomic)
        if hessian:
            if not self.get_supports_hessian():
                raise NotImplementedError(
                    "A Hessian requires a differentiable live pt_expt energy model."
                )
            definition = DeepPot._energy_output_def(hessian=True)
            request_defs = [*request_defs, definition["energy_derv_r_derv_r"]]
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
            spins = np.ascontiguousarray(spins).reshape(numb_test, natoms, 3)
        args = (
            coords,
            cells,
            atom_types,
            fparam,
            aparam,
            request_defs,
            charge_spin,
            spins,
        )
        function = self._eval_model
        if hessian:
            function = self._eval_model_hessian
        elif self.metadata.get("lower_input_kind") in ("graph", CANONICAL_LOWER_KIND):
            function = self._eval_model_graph
            args = (*args, kwargs.get("_input_versions", (None, None)))
        with nullcontext() if self.eager else torch.inference_mode():
            out = self._eval_func(function, numb_test, natoms)(*args)
        return self._named_outputs(request_defs, out)

    def _eval_model_hessian(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        fparam: np.ndarray | None,
        aparam: np.ndarray | None,
        request_defs: list[OutputVariableDef],
        charge_spin: np.ndarray | None,
        spins: np.ndarray | None,
    ) -> tuple[np.ndarray, ...]:
        """Keep the rectangular local atom axes through the derivative calculation."""
        from deepmd.dpmodel.train.inference import (
            infer_compile_enabled,
        )
        from deepmd.pt_expt.utils.amp import (
            MatmulPrecisionPolicy,
        )

        atomic = self._needs_atomic_virial(request_defs)
        nframes, natoms = coords.shape[:2]
        compiled = self._compiled_hessian_model if infer_compile_enabled() else None
        with (
            torch.inference_mode(False),
            torch.enable_grad(),
            MatmulPrecisionPolicy(False).projected("exact"),
        ):
            if self.metadata["lower_input_kind"] == "graph":
                result = self._graph_hessian(
                    compiled,
                    coords,
                    cells,
                    atom_types,
                    fparam,
                    aparam,
                    charge_spin,
                    spins,
                    atomic,
                )
            else:
                from deepmd.pt_expt.execution.graph import (
                    evaluate_nlist,
                    fold_extended_outputs,
                )

                inputs, mapping, _, _ = self._prepare_nlist_inputs(
                    coords, cells, atom_types, fparam, aparam, charge_spin
                )
                ext_spin = None
                if spins is not None:
                    spin = torch.as_tensor(
                        spins, dtype=torch.float64, device=self._device
                    )
                    ext_spin = torch.gather(
                        spin, 1, mapping[..., None].expand(-1, -1, 3)
                    )
                if compiled is not None:
                    result = compiled.compiled_nlist_lower(
                        *inputs,
                        ext_spin=ext_spin,
                        compute_hessian=True,
                        do_atomic_virial=atomic,
                    )
                else:
                    raw = evaluate_nlist(
                        self._model,
                        inputs[0].detach().requires_grad_(True),
                        *inputs[1:],
                        ext_spin=ext_spin,
                        hessian_width=natoms,
                        do_atomic_virial=atomic,
                    )
                    result = fold_extended_outputs(raw, mapping, natoms)
        if result.get("hessian") is None:
            raise RuntimeError("The energy model did not return the requested Hessian.")
        keys = tuple(type(self)._OUTDEF_DP2BACKEND[d.name] for d in request_defs)
        return self._collect_outputs(result, request_defs, keys, nframes, natoms)

    def _eval_model(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        fparam: np.ndarray | None,
        aparam: np.ndarray | None,
        request_defs: list[OutputVariableDef],
        charge_spin: np.ndarray | None = None,
        spins: np.ndarray | None = None,
    ) -> tuple[np.ndarray, ...]:
        """Evaluate an extended-coordinate lower and fold ghosts back to their owners."""
        edge_vec = self.metadata.get("lower_input_kind") == "edge_vec"
        inputs, mapping, nframes, natoms = self._prepare_nlist_inputs(
            coords, cells, atom_types, fparam, aparam, charge_spin, edge_vec=edge_vec
        )
        if spins is not None:
            spin = torch.as_tensor(
                spins,
                dtype=torch.float64,
                device=self._device,
            )
            # Edge-vector models read owner spins. Virtual sites share the
            # periodic image map of the extended coordinates.
            if edge_vec:
                inputs = (*inputs[:6], spin, *inputs[6:])
            else:
                batch = torch.arange(nframes, dtype=torch.int64, device=self._device)
                inputs = (*inputs[:2], spin[batch[:, None], mapping], *inputs[2:])

        raw = self.runner(*inputs)
        # A local fold of the real-atom virials omits the virtual sites.
        virial = raw.get("energy_derv_c_redu") if spins is not None else None
        result = communicate_extended_output(
            raw,
            self._model_output_def,
            mapping,
            do_atomic_virial=self._needs_atomic_virial(request_defs),
        )
        if virial is not None:
            result["energy_derv_c_redu"] = virial
        keys = tuple(d.name for d in request_defs)
        return self._collect_outputs(result, request_defs, keys, nframes, natoms)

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
        """Return the checkpoint or archived weights independently of the active state."""
        if self._model_json:
            return self._model_data(self._model_json)
        # Only the loader can establish that an archive is metadata-only.
        # A path alone still permits recovery via the file serializer.
        if "_model" in vars(self):
            self._require_dpmodel("serialize")
            if self.eager:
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
        """Recognize native and virtual-atom spin models."""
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

    def _eval_feature(
        self,
        feature: str,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        fparam: np.ndarray | None,
        aparam: np.ndarray | None,
        charge_spin: np.ndarray | None,
        **kwargs: Any,
    ) -> np.ndarray:
        self._require_dpmodel(f"eval_{feature}")
        if self._is_spin_model():
            raise NotImplementedError(
                f"eval_{feature} is not supported for spin models."
            )
        dp_am = self._dpmodel.get_dp_atomic_model()
        if dp_am is None:
            raise NotImplementedError(
                f"eval_{feature} is not supported for this model type "
                f"({type(self._dpmodel).__name__})."
            )
        self._folded_charge_state(charge_spin)
        coords, cells, atom_types, fparam, aparam, nf, na = self._batch_inputs(
            coords, cells, atom_types, fparam, aparam
        )
        return self._eval_func(self._eval_feature_batch, nf, na)(
            coords, cells, atom_types, fparam, aparam, charge_spin, dp_am, feature
        )

    def _eval_feature_batch(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        fparam: np.ndarray | None,
        aparam: np.ndarray | None,
        charge_spin: np.ndarray | None,
        dp_am: torch.nn.Module,
        feature: str,
    ) -> np.ndarray:
        inputs, _, nframes, natoms = self._prepare_nlist_inputs(
            coords, cells, atom_types, fparam, aparam, charge_spin
        )
        ext_coord_t, ext_atype_t, nlist_t, mapping_t, fparam_t, aparam_t, _ = inputs
        # The deserialized descriptor owns its conditioning state separately
        # from the compiled lower prepared above.
        charge_spin_t = self._make_dpmodel_charge_spin_input(nframes, charge_spin)
        with torch.no_grad():
            descriptor, *components = dp_am.descriptor(
                ext_coord_t,
                ext_atype_t,
                nlist_t,
                mapping=mapping_t,
                charge_spin=charge_spin_t if dp_am.has_chg_spin_ebd() else None,
            )
            if feature == "descriptor":
                return descriptor.detach().cpu().numpy()
            rot_mat, g2, h2, _sw = components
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

    def _check_embedding(self, charge_spin: np.ndarray | None) -> None:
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
                f"eval_embedding evaluates the neighbor-graph forward, which "
                f"this model ({type(self._dpmodel).__name__}) does not support."
            )
        self._folded_charge_state(charge_spin)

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
