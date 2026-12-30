# SPDX-License-Identifier: LGPL-3.0-or-later
"""Inference and feature extraction with exportable PyTorch models."""

from typing import (
    TYPE_CHECKING,
    Any,
    Optional,
)

import numpy as np
import torch

from deepmd.dpmodel.model.make_model import (
    grid_input_coordinates,
)
from deepmd.dpmodel.output_def import (
    ModelOutputDef,
    OutputVariableCategory,
    OutputVariableDef,
)
from deepmd.execution.runtime.batch_size import (
    AutoBatchSize,
)
from deepmd.export.archive import (
    decode_model_record,
)
from deepmd.infer.charge_state import (
    charge_states_per_frame,
    single_charge_state,
)
from deepmd.infer.deep_pot import (
    DeepPot,
)
from deepmd.infer.graph_eval import (
    GraphEvaluator,
)
from deepmd.kernels.utils import (
    kernel_target,
)

if TYPE_CHECKING:
    import ase.neighborlist

    from deepmd.infer.graph_session import (
        GraphSession,
    )


class InferenceSession(GraphEvaluator):
    """Evaluate live PyTorch models and exported programs on neighbor graphs.

    Parameters
    ----------
    model_file : str or torch.nn.Module or dict
        The name of a .pt, .pte or .pt2 model file, a live module or its
        serialized model record.
    output_def : ModelOutputDef, optional
        Requested outputs. Defaults to the selected model's output definition.
    *args : list
        Positional arguments.
    auto_batch_size : bool or int or AutoBatchSize, default: True
        If True, automatic batch size will be used. If int, it will be used
        as the initial batch size.
    neighbor_list : ase.neighborlist.NewPrimitiveNeighborList, optional
        The ASE neighbor list for a bounded neighborhood. If None, the
        neighbor list will be built natively. Explicit neighbor lists are
        rejected for models that need the complete cutoff neighborhood. Use
        ``neighbor_graph_method="ase"`` for ASE-based graph construction.
    nlist_backend : str, default: "auto"
        Bounded models accept ``"auto"``, ``"vesin"``, ``"nv"`` and ``"native"``.
        Grid and bounded spin models use the native search by default.
        For full neighborhoods leave ``nlist_backend="auto"`` and set
        ``neighbor_graph_method``.
    neighbor_graph_method : str, default: "auto"
        Search for all neighbors within the cutoff. The default selects an
        available search for the device and frame count. Explicit choices are
        ``"dense"``, ``"ase"``, ``"cell"``, ``"vesin"`` and ``"nv"``. The CPU-only
        ``"cell"`` search transfers the graph to the model device before inference.
    neighbor_skin : float, default: 0.0
        Neighbor-search skin in angstrom. Zero disables Verlet caching.
    **kwargs : dict
        Keyword arguments.
    """

    @torch.inference_mode(False)
    def __init__(
        self,
        model_file: str | torch.nn.Module | dict,
        output_def: ModelOutputDef | None = None,
        *args: Any,
        auto_batch_size: bool | int | AutoBatchSize = True,
        neighbor_list: Optional["ase.neighborlist.NewPrimitiveNeighborList"] = None,
        nlist_backend: str = "auto",
        neighbor_graph_method: str = "auto",
        neighbor_skin: float = 0.0,
        **kwargs: Any,
    ) -> None:
        self.neighbor_list = neighbor_list
        self._load_model(model_file, kwargs.get("head"), kwargs.get("device"))
        self._bind_interface(output_def)
        self.graph_outputs = self._model_output_def.translated(self._output_kind)
        self._setup_neighbors(nlist_backend, neighbor_graph_method, neighbor_skin)

        self.auto_batch_size = AutoBatchSize.from_option(
            auto_batch_size, device=self._device
        )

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

    def get_supports_hessian(self) -> bool:
        """Only live energy models with coordinate gradients can differentiate forces."""
        return (
            self.eager
            and self.model_type is DeepPot
            and self._model.do_grad_r("energy")
        )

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
        request_defs = self._get_request_defs(atomic, output=kwargs.get("_output"))
        if hessian:
            if not self.get_supports_hessian():
                raise NotImplementedError(
                    "A Hessian requires a differentiable live energy model."
                )
            definition = DeepPot._energy_output_def(hessian=True)
            request_defs = [*request_defs, definition["energy_derv_r_derv_r"]]
        elif not atomic and not kwargs.get("_request_virial", True):
            request_defs = [
                d
                for d in request_defs
                if d.category != OutputVariableCategory.DERV_C_REDU
            ]
        grid = self._standard_grid(
            kwargs.get("grid"), numb_test, required=self.metadata["has_grid"]
        )
        coords, cells, grid = grid_input_coordinates(coords, cells, grid, aparam)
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
        if hessian:
            function = self._eval_model_hessian
        else:
            function = self._eval_model_graph
            args = (*args, kwargs.get("_input_versions", (None, None)), grid)
        # Live derivatives need ordinary tensors from input construction
        # onward. GraphRequest disables gradients for energy-only calls.
        with torch.inference_mode(not self.eager):
            width = natoms if grid is None else natoms + grid.shape[1]
            out = self._eval_func(function, numb_test, width)(*args)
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
        from deepmd.execution.runtime.precision import (
            MatmulPrecisionPolicy,
        )

        atomic = self._needs_atomic_virial(request_defs)
        nframes, natoms = coords.shape[:2]
        with (
            kernel_target(self._device),
            torch.inference_mode(False),
            torch.enable_grad(),
            MatmulPrecisionPolicy(False).projected("exact"),
        ):
            result = self._graph_hessian(
                self.exported_module.executor,
                coords,
                cells,
                atom_types,
                fparam,
                aparam,
                charge_spin,
                spins,
                atomic,
            )
        if result.get("hessian") is None:
            raise RuntimeError("The energy model did not return the requested Hessian.")
        keys = tuple(self._output_keys.get(d.name) for d in request_defs)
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
                "with `dp freeze`, which stores 'model.json'."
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
        from deepmd.model.spin_model import (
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
        """Return the descriptor of each atom in native precision."""
        return self._eval_feature(
            "descriptor",
            coords,
            cells,
            atom_types,
            fparam,
            aparam,
            charge_spin,
            **kwargs,
        )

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
        """Return the last hidden fitting activation of each atom."""
        return self._eval_feature(
            "fitting_last_layer",
            coords,
            cells,
            atom_types,
            fparam,
            aparam,
            charge_spin,
            **kwargs,
        )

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
        """Return descriptors, atomic features and their per-frame sums."""
        if dtype not in ("fp32", "fp64", "native"):
            raise ValueError("dtype must be one of 'fp32', 'fp64', or 'native'.")
        coords, cells, atom_types, fparam, aparam, nf, na = self._batch_inputs(
            coords, cells, atom_types, fparam, aparam
        )
        charge_spin = self._prepare_embedding(nf, charge_spin)
        return self._eval_func(self._eval_embedding, nf, na)(
            coords, cells, atom_types, fparam, aparam, charge_spin, dtype
        )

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
        if self._is_spin:
            raise NotImplementedError(
                f"eval_{feature} is not supported for spin models."
            )
        coords, cells, atom_types, fparam, aparam, nf, na = self._batch_inputs(
            coords, cells, atom_types, fparam, aparam
        )
        charge_spin = self._prepare_charge_spin(nf, charge_spin, introspection=True)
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
        if self._is_spin:
            raise NotImplementedError(
                "eval_embedding is not supported for spin models."
            )
        self._require_dpmodel("eval_embedding")
        if not self._supports_embedding:
            raise NotImplementedError(
                "eval_embedding requires neighbor-graph access to both a learned "
                "descriptor and the input of a shared fitting output layer."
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
            batch, inputs = self._prepare_graph_batch(
                coords,
                cells,
                atom_types,
                fparam,
                aparam,
                charge_spin,
                descriptor_only=output == "descriptor",
            )
            features = self._dpmodel.atomic_model.forward_common_embedding_graph(
                batch.graph,
                inputs.atype,
                fparam=inputs.fparam,
                aparam=inputs.aparam,
                charge_spin=inputs.charge_spin,
                output=output,
            )
            if batch.node_index is not None:
                features = batch.restore(
                    features,
                    {},
                    natoms,
                    extra_nodes=("descriptor", "atomic_feature"),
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
