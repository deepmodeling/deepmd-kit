# SPDX-License-Identifier: LGPL-3.0-or-later
"""Inference and feature extraction with exportable PyTorch models."""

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
    OutputVariableCategory,
    OutputVariableDef,
)
from deepmd.infer.deep_pot import (
    DeepPot,
)
from deepmd.infer.model_type import (
    evaluator_type,
)
from deepmd.pt_expt.export.archive import (
    decode_model_record,
)
from deepmd.pt_expt.infer.auto_batch_size import (
    AutoBatchSize,
)
from deepmd.pt_expt.infer.charge_state import (
    charge_states_per_frame,
    single_charge_state,
)
from deepmd.pt_expt.infer.graph_eval import (
    GraphEvaluator,
)
from deepmd.pt_expt.kernels.utils import (
    kernel_target,
)
from deepmd.pt_expt.neighbor.canonical_graph import (
    CANONICAL_LOWER_KIND,
)

if TYPE_CHECKING:
    import ase.neighborlist

    from deepmd.infer.deep_eval import DeepEval as DeepEvalWrapper
    from deepmd.pt_expt.execution.model import (
        ModelExecutor,
    )
    from deepmd.pt_expt.infer.graph_session import (
        GraphSession,
    )


class DeepEval(GraphEvaluator):
    """PyTorch Exportable backend implementation of DeepEval.

    Evaluates training checkpoints and frozen archives with model-specific
    graph or extended-coordinate inputs.

    Parameters
    ----------
    model_file : str or torch.nn.Module or dict
        The name of a .pt, .pte or .pt2 model file, a live module or its
        serialized model record.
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
        :func:`~deepmd.pt_expt.neighbor.graph_builder.resolve_auto_graph_builder`
        at each eval call (CUDA: ``vesin`` for one frame if importable, then
        ``nv`` if importable, otherwise ``dense``). Explicit
        ``"dense"`` / ``"ase"`` / ``"cell"`` / ``"vesin"`` / ``"nv"``
        choices are preserved. The CPU-only ``cell`` search runs on the host;
        its graph tensors are transferred to the model device before inference.
        Use ``nlist_backend`` for models with an extended neighbor list.
    neighbor_skin : float, default: 0.0
        Neighbor-search skin in angstrom. Zero disables Verlet caching.
    **kwargs : dict
        Keyword arguments.
    """

    # The model identifies its own outputs. Requests use the wrapper's
    # output definition only when evaluating a batch.
    _supports_late_output_def = True

    @torch.inference_mode(False)
    def __init__(
        self,
        model_file: str | torch.nn.Module | dict,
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
        self._setup_neighbors(nlist_backend, neighbor_graph_method, neighbor_skin)

        if isinstance(auto_batch_size, bool):
            self.auto_batch_size = (
                AutoBatchSize(device=self._device) if auto_batch_size else None
            )
        elif isinstance(auto_batch_size, int):
            self.auto_batch_size = AutoBatchSize(auto_batch_size, device=self._device)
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
        """Return the width of frame parameters."""
        return int(self.metadata["dim_fparam"])

    def has_default_fparam(self) -> bool:
        """Whether the model supplies defaults for frame parameters."""
        return bool(self.metadata["has_default_fparam"])

    def get_dim_aparam(self) -> int:
        """Return the width of atomic parameters."""
        return int(self.metadata["dim_aparam"])

    def has_chg_spin_ebd(self) -> bool:
        """Whether the model uses charge and spin conditioning."""
        return bool(self.metadata["has_chg_spin_ebd"])

    def has_default_chg_spin(self) -> bool:
        """Whether the model supplies a default charge state."""
        return self.metadata["default_chg_spin"] is not None

    def get_dim_chg_spin(self) -> int:
        """Return the condition width, zero for absent or pre-folded states."""
        return int(self.metadata["dim_chg_spin"])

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

    def _prepare_charge_spin(
        self,
        nframes: int,
        charge_spin: np.ndarray | None,
        *,
        introspection: bool = False,
    ) -> np.ndarray | None:
        """Resolve one request before the batcher slices its frame inputs.

        A folded condition belongs to the tables shared by every batch. The
        compiled lower and the deserialized descriptor own independent tables.
        Only an explicit forward input has a frame axis to split.
        """
        fold = self._charge_state_fold
        if fold is None:
            if charge_spin is None:
                return None
            width = self.get_dim_chg_spin()
            if not width:
                raise ValueError(
                    f"charge_spin was given, but {self._no_runtime_condition_reason()}"
                )
            return charge_states_per_frame(charge_spin, nframes, width)

        if charge_spin is None:
            charge_spin = self.metadata["default_chg_spin"]
        state = fold.resolve(charge_spin)
        if introspection:
            if state != self._dpmodel_charge_state:
                learned, _ = self._dpmodel.atomic_model.fused_decomposition()
                learned.descriptor.apply_charge_state(state)
                self._dpmodel_charge_state = state
        elif state != fold.current:
            # A captured forward holds pointers to the folded constants.
            if self._session is not None:
                self._session.invalidate()
            fold.apply(state)
        return None

    def _make_charge_spin_input(
        self,
        nframes: int,
        charge_spin: np.ndarray | None = None,
        *,
        session: "GraphSession | None" = None,
    ) -> torch.Tensor | None:
        """Construct the forward input from the validated conditions of this batch."""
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

    def _charge_spin_tensor(
        self, nframes: int, charge_spin: np.ndarray | None, dim_chg_spin: int
    ) -> torch.Tensor | None:
        """Upload the frame conditions or broadcast the model's default state."""
        if dim_chg_spin == 0:
            return None
        if charge_spin is not None:
            return torch.tensor(charge_spin, dtype=torch.float64, device=self._device)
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
        return evaluator_type(self.metadata["output_kind"])

    def get_sel_type(self) -> list[int]:
        """Get the selected atom types of this model.

        Only atoms with selected atom types have atomic contribution
        to the result of the model.
        If returning an empty list, all atom types are selected.
        """
        return list(self.metadata["sel_type"])

    def get_numb_dos(self) -> int:
        """Return the number of DOS bins."""
        if self.metadata["output_kind"] != "dos":
            return 0
        return int(self._model_output_def["dos"].shape[0])

    def get_var_name(self) -> str:
        """Return the name of the fitted property."""
        name = self.metadata["var_name"]
        if name is None:
            raise NotImplementedError(
                "get_var_name is only available for property models."
            )
        return name

    def get_task_dim(self) -> int:
        """Return the dimension of the fitted property."""
        if self.metadata["task_dim"] is None:
            raise NotImplementedError(
                "get_task_dim is only available for property models."
            )
        return int(self.metadata["task_dim"])

    def get_intensive(self) -> bool:
        """Return whether the fitted property is intensive."""
        if self.metadata["var_name"] is None:
            raise NotImplementedError(
                "get_intensive is only available for property models."
            )
        return bool(self.metadata["intensive"])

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
    def _hessian_executor(self) -> "ModelExecutor":
        """Share the selected live weights and cache traces across Hessian requests."""
        from deepmd.pt_expt.execution.compat import (
            check_compile_torch_version,
        )
        from deepmd.pt_expt.execution.model import (
            ModelExecutor,
        )

        check_compile_torch_version()
        return ModelExecutor(self._model, compile_eval=True)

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
            and will override the default. A folded archive serves one shared
            state per request, given once or repeated for every frame.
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
        graph = self.metadata.get("lower_input_kind") in ("graph", CANONICAL_LOWER_KIND)
        if hessian:
            if not self.get_supports_hessian():
                raise NotImplementedError(
                    "A Hessian requires a differentiable live pt_expt energy model."
                )
            definition = DeepPot._energy_output_def(hessian=True)
            request_defs = [*request_defs, definition["energy_derv_r_derv_r"]]
        elif graph and not atomic and not kwargs.get("_request_virial", True):
            request_defs = [
                d
                for d in request_defs
                if d.category != OutputVariableCategory.DERV_C_REDU
            ]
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
            self._prepare_charge_spin(numb_test, charge_spin),
            spins,
        )
        function = self._eval_model
        if hessian:
            function = self._eval_model_hessian
        elif graph:
            function = self._eval_model_graph
            args = (*args, kwargs.get("_input_versions", (None, None)))
        # Live derivatives need ordinary tensors from input construction
        # onward. GraphRequest disables gradients for energy-only calls.
        with torch.inference_mode(not self.eager):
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
        from deepmd.pt_expt.runtime.precision import (
            MatmulPrecisionPolicy,
        )

        atomic = self._needs_atomic_virial(request_defs)
        nframes, natoms = coords.shape[:2]
        compiled = self._hessian_executor if infer_compile_enabled() else None
        with (
            kernel_target(self._device),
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
                    coords, cells, atom_types, fparam, aparam, charge_spin, spin=spins
                )
                ext_spin = None
                if spins is not None:
                    ext_spin = inputs[2]
                    inputs = (*inputs[:2], *inputs[3:])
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
        inputs, mapping, nframes, natoms = self._prepare_nlist_inputs(
            coords, cells, atom_types, fparam, aparam, charge_spin, spin=spins
        )
        atomic = self._needs_atomic_virial(request_defs)
        raw = (
            self.runner(*inputs, do_atomic_virial=atomic)
            if self.eager
            else self.runner(*inputs)
        )
        # A local fold of the real-atom virials omits the virtual sites.
        virial = raw.get("energy_derv_c_redu") if spins is not None else None
        result = communicate_extended_output(
            raw,
            self._model_output_def,
            mapping,
            do_atomic_virial=atomic,
        )
        if virial is not None:
            result["energy_derv_c_redu"] = virial
        return self._collect_outputs(result, request_defs, None, nframes, natoms)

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
        from deepmd.dpmodel.elements.configuration import (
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
            return decode_model_record(self._model_json)["model"]
        self._require_dpmodel("serialize")
        return self._dpmodel.serialize()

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

        from deepmd.dpmodel.nn.type_embed import TypeEmbedNet as TypeEmbedNetDP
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
        coords, cells, atom_types, fparam, aparam, nf, na = self._batch_inputs(
            coords, cells, atom_types, fparam, aparam
        )
        charge_spin = self._prepare_charge_spin(nf, charge_spin, introspection=True)
        if (
            self.metadata["lower_input_kind"] == "nlist"
            and self._dpmodel.get_dp_atomic_model() is None
        ):
            raise NotImplementedError(
                f"eval_{feature} is not supported for this model type "
                f"({type(self._dpmodel).__name__})."
            )
        return self._eval_func(self._eval_embedding, nf, na)(
            coords,
            cells,
            atom_types,
            fparam,
            aparam,
            charge_spin,
            output="descriptor" if feature == "descriptor" else "atomic_feature",
        )

    def _prepare_embedding(
        self, nframes: int, charge_spin: np.ndarray | None
    ) -> np.ndarray | None:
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
                f"eval_embedding requires a model with neighbor-graph support, "
                f"which {type(self._dpmodel).__name__} does not provide."
            )
        return self._prepare_charge_spin(nframes, charge_spin, introspection=True)

    @torch.no_grad()
    def _eval_embedding(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        fparam: np.ndarray | None,
        aparam: np.ndarray | None,
        charge_spin: np.ndarray | None,
        dtype: str = "native",
        *,
        output: str = "all",
    ) -> np.ndarray | tuple[np.ndarray, ...]:
        """Evaluate the requested features using the deployed neighbor selection."""
        nframes, natoms = coords.shape[:2]
        with kernel_target(self._device):
            if self.metadata["lower_input_kind"] == "nlist":
                inputs, _, _, _ = self._prepare_nlist_inputs(
                    coords, cells, atom_types, fparam, aparam, charge_spin
                )
                features = self._nlist_features(*inputs, output=output)
            else:
                graph, atype_t, _, _ = self._build_device_graph(
                    coords, cells, atom_types, canonical=False
                )
                fparam_t = aparam_t = None
                if output != "descriptor":
                    fparam_t, aparam_t = self._prepare_optional_lower_inputs(
                        fparam, aparam, nframes, natoms, self._device
                    )
                    if aparam_t is not None:
                        aparam_t = aparam_t.flatten(0, 1)
                features = self._dpmodel.atomic_model.forward_common_embedding_graph(
                    graph,
                    atype_t,
                    fparam=fparam_t,
                    aparam=aparam_t,
                    charge_spin=self._make_charge_spin_input(nframes, charge_spin),
                    output=output,
                )

        def emit(name: str, *axes: int) -> np.ndarray:
            value = features[name]
            if dtype != "native":
                value = value.to(torch.float32 if dtype == "fp32" else torch.float64)
            return value.cpu().numpy().reshape(*axes, value.shape[-1])

        if output != "all":
            return emit(output, nframes, natoms)
        return (
            emit("descriptor", nframes, natoms),
            emit("atomic_feature", nframes, natoms),
            emit("structural_feature", nframes),
        )

    def _nlist_features(
        self,
        coord: torch.Tensor,
        atype: torch.Tensor,
        nlist: torch.Tensor,
        mapping: torch.Tensor,
        fparam: torch.Tensor | None,
        aparam: torch.Tensor | None,
        charge_spin: torch.Tensor | None,
        *,
        output: str,
    ) -> dict[str, torch.Tensor]:
        """Use the deployed slot layout, including the exporter's padding."""
        if not self.eager:
            from deepmd.pt_expt.model.make_model import (
                _pad_nlist_for_export,
            )

            nlist = _pad_nlist_for_export(nlist)
        return self._dpmodel.call_common_lower(
            coord,
            atype,
            nlist,
            mapping=mapping,
            fparam=fparam,
            aparam=aparam,
            charge_spin=charge_spin,
            embedding_output=output,
        )
