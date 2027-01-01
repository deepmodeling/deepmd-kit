# SPDX-License-Identifier: LGPL-3.0-or-later
from __future__ import (
    annotations,
)

import io
import json
import logging
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np
import torch

from deepmd.config.branches import (
    get_model_dict,
    resolve_checkpoint_head,
)
from deepmd.config.bridging import (
    is_bridged_sezm_config,
)
from deepmd.dpmodel.common import PRECISION_DICT as NP_PRECISION_DICT
from deepmd.dpmodel.elements.configuration import (
    sort_element_type,
)
from deepmd.dpmodel.model.base_model import (
    get_property_var_name,
)
from deepmd.infer.batch_size import (
    RetrySignal,
)
from deepmd.infer.deep_density import (
    DeepDensity,
)
from deepmd.infer.deep_dipole import (
    DeepDipole,
)
from deepmd.infer.deep_dos import (
    DeepDOS,
)
from deepmd.infer.deep_eval import DeepEval as DeepEvalWrapper
from deepmd.infer.deep_eval import (
    FeatureEvaluator,
)
from deepmd.infer.deep_polar import (
    DeepGlobalPolar,
    DeepPolar,
)
from deepmd.infer.deep_population import (
    DeepPopulation,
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
from deepmd.pt.model.model import (
    SeZMModel,
    SeZMNativeSpinModel,
    get_model,
)
from deepmd.pt.model.model.transform_output import (
    communicate_extended_output,
)
from deepmd.pt.model.network.network import (
    TypeEmbedNetConsistent,
)
from deepmd.pt.train.wrapper import (
    ModelWrapper,
)
from deepmd.pt.utils.utils import (
    to_numpy_array,
)
from deepmd.pt_expt.checkpoint import (
    detect_pt_checkpoint_backend,
    select_checkpoint_head,
)
from deepmd.pt_expt.infer.auto_batch_size import (
    AutoBatchSize,
)
from deepmd.pt_expt.kernels.utils import (
    kernel_target,
)
from deepmd.pt_expt.neighbor.auto_neighbor_list import (
    make_neighbor_list,
)
from deepmd.pt_expt.neighbor.vesin_search import (
    VesinNeighborSearch,
)
from deepmd.pt_expt.runtime import (
    env,
)
from deepmd.pt_expt.runtime.env import (
    GLOBAL_PT_FLOAT_PRECISION,
    RESERVED_PRECISION_DICT,
)
from deepmd.pt_expt.runtime.tensor import (
    to_torch_tensor,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

    from ase.neighborlist import (
        NewPrimitiveNeighborList,
    )

    from deepmd.dpmodel.output_def import (
        ModelOutputDef,
        OutputVariableDef,
    )
    from deepmd.pt.model.model.model import (
        BaseModel,
    )

log = logging.getLogger(__name__)


_EMBEDDING_DTYPE_TO_TORCH = {
    "fp32": torch.float32,
    "fp64": torch.float64,
}


def _is_sezm_model_params(model_params: dict[str, Any]) -> bool:
    """Return whether the params describe a SeZM / DPA4 model."""
    model_type = str(model_params.get("type", "")).lower()
    if model_type in {"sezm", "dpa4"}:
        return True
    # canonical bridged spelling: linear_ener over [dpa4, inner_potential],
    # realized by the pt backend as a SeZMModel
    if is_bridged_sezm_config(model_params):
        return True
    descriptor = model_params.get("descriptor")
    if isinstance(descriptor, dict):
        descriptor_type = str(descriptor.get("type", "")).lower()
        return descriptor_type in {"sezm", "dpa4"}
    return False


class DeepEval(FeatureEvaluator):
    """PyTorch backend implementation of DeepEval.

    Parameters
    ----------
    model_file : Path
        The name of the frozen model file.
    output_def : ModelOutputDef
        The output definition of the model.
    *args : list
        Positional arguments.
    auto_batch_size : bool or int or AutomaticBatchSize, default: True
        If True, automatic batch size will be used. If int, it will be used
        as the initial batch size.
    neighbor_list : ase.neighborlist.NewPrimitiveNeighborList, optional
        External neighbor lists are unsupported for SeZM/DPA4. Use
        ``neighbor_graph_method`` to select its full-neighborhood search.
    nlist_backend : str, default: "auto"
        Extended-coordinate neighbor search: ``"auto"``, ``"native"``,
        ``"vesin"``, or ``"nv"``. Auto prefers Vesin for a single frame and
        Toolkit-Ops for CUDA batches when available.
    neighbor_graph_method : str, default: "auto"
        SeZM/DPA4 inference search: ``"auto"``, ``"vesin"``, or ``"nv"``.
        The strategy runs inside the model's native forward geometry stage.
    neighbor_skin : float, default: 0.0
        Vesin candidate-search skin in angstrom. Zero disables Verlet caching.
    **kwargs : dict
        Keyword arguments.
    """

    # Only evaluation uses the requested output schema.
    _supports_late_output_def = True

    def __init__(
        self,
        model_file: str,
        output_def: ModelOutputDef,
        *args: Any,
        auto_batch_size: bool | int | AutoBatchSize = True,
        neighbor_list: NewPrimitiveNeighborList | None = None,
        head: str | int | None = None,
        no_jit: bool = False,
        nlist_backend: str = "auto",
        neighbor_graph_method: str = "auto",
        neighbor_skin: float = 0.0,
        **kwargs: Any,
    ) -> None:
        self.output_def = output_def
        self.model_path = model_file
        self.neighbor_list = neighbor_list
        self._neighbor_graph_method = neighbor_graph_method
        self._vesin_search = VesinNeighborSearch(skin=neighbor_skin)
        # data modifier, populated only for frozen .pth models that carry one
        self.modifier = None
        if str(self.model_path).endswith(".pt"):
            state_dict = self._take_checkpoint(model_file)
            if detect_pt_checkpoint_backend(state_dict) == "pt-expt":
                raise ValueError(
                    "Checkpoint uses the PT-expt parameter dialect. "
                    "Load it with `dp --pt-expt`."
                )
            state_dict, self.model_def_script, head = select_checkpoint_head(
                state_dict, head
            )
            self.multi_task = head is not None
            self.input_param = state_dict["_extra_state"]["model_params"]
            with kernel_target(env.DEVICE):
                model = get_model(self.input_param).to(env.DEVICE)
            graph_lower = model.export_lower_input_kind() == "graph"
            disable_jit = no_jit or graph_lower
            if not self.input_param.get("hessian_mode") and not disable_jit:
                model = torch.jit.script(model)
            self.dp = ModelWrapper(model)
            missing, unexpected = self.dp.load_state_dict(state_dict, strict=False)
            if isinstance(model, SeZMModel) and model.get_active_mode() == "dens":
                raise ValueError(
                    "SeZM/DPA4 denoising inference truncates neighbors to sel. "
                    "Use an energy checkpoint for full-neighborhood inference."
                )
            if missing:
                if isinstance(model, SeZMNativeSpinModel):
                    missing_weights = set(missing).intersection(
                        name for name, _ in self.dp.named_parameters()
                    )
                    if missing_weights:
                        raise ValueError(
                            "Cannot evaluate a native-spin DPA4 checkpoint with missing "
                            f"weights: {', '.join(sorted(missing_weights))}. Models trained "
                            "with the previous native-spin architecture require retraining."
                        )
                log.warning(
                    "Checkpoint loaded with missing keys (likely from an older "
                    "version): %s",
                    missing,
                )
            if unexpected:
                log.warning(
                    "Checkpoint loaded with unexpected keys: %s",
                    unexpected,
                )
        elif str(self.model_path).endswith(".pth"):
            resolve_checkpoint_head(None, head)
            extra_files = {"data_modifier.pth": ""}
            model = torch.jit.load(
                model_file, map_location=env.DEVICE, _extra_files=extra_files
            )
            modifier = None
            # Load modifier if it exists in extra_files
            if len(extra_files["data_modifier.pth"]) > 0:
                # Create a file-like object from the in-memory data
                modifier_data = extra_files["data_modifier.pth"]
                if isinstance(modifier_data, bytes):
                    modifier_data = io.BytesIO(modifier_data)
                # Load the modifier directly from the file-like object
                modifier = torch.jit.load(modifier_data, map_location=env.DEVICE)
            self.dp = ModelWrapper(model, modifier=modifier)
            self.modifier = modifier
            model_def_script = self.dp.model["Default"].get_model_def_script()
            if model_def_script:
                self.model_def_script = json.loads(model_def_script)
            else:
                self.model_def_script = {}
            graph_lower = _is_sezm_model_params(self.model_def_script)
        else:
            raise ValueError("Unknown model file format!")
        self.dp.eval()
        self.rcut = self.dp.model["Default"].get_rcut()
        self.type_map = self.dp.model["Default"].get_type_map()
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
        self._has_spin = getattr(self.dp.model["Default"], "has_spin", False)
        if callable(self._has_spin):
            self._has_spin = self._has_spin()
        selected_model_params = getattr(self, "input_param", self.model_def_script)
        self._has_hessian = selected_model_params.get("hessian_mode", False)
        if graph_lower and self.neighbor_list is not None:
            raise ValueError(
                "neighbor_list cannot be used with a SeZM/DPA4 graph model. "
                "Use neighbor_graph_method to select its neighbor search."
            )
        self._uses_edge_schema = graph_lower and not self._has_spin
        self._setup_nlist_backend(nlist_backend)

    def _setup_nlist_backend(self, nlist_backend: str) -> None:
        """Resolve the neighbor-list construction strategy from a user choice.

        ``"native"`` retains the model's unbuffered construction policy and
        ignores ``neighbor_skin``. For self-built SeZM/DPA4 models this is a
        batch-aware Vesin/NV strategy, with dense carry-all edges only when both
        optional libraries are unavailable. Other models retain their native
        extended-coordinate construction. ``"vesin"`` / ``"nv"`` force the
        corresponding search (raising for unavailable or unsupported inputs);
        ``"auto"`` selects by frame count and available libraries. Results are
        unchanged either way -- only the neighbor-search cost differs.
        """
        inner = self.dp.model["Default"]
        self_built = getattr(inner, "use_self_built_nlist", None)
        if callable(self_built) and self_built():
            # The strategy belongs to the model's geometry stage. Keeping the
            # native forward entry preserves its compiled core computation.
            configure = getattr(inner, "set_inference_neighbor_list", None)
            self._nlist_builder = None
            if not callable(configure):
                return
            method = self._neighbor_graph_method
            if method not in ("auto", "vesin", "nv"):
                raise ValueError(
                    "PT SeZM/DPA4 supports neighbor_graph_method 'auto', "
                    f"'vesin', or 'nv'; got {method!r}."
                )
            if method != "auto" and nlist_backend != "auto":
                raise ValueError(
                    "Select only one of neighbor_graph_method and nlist_backend."
                )
            if method == "auto":
                method = nlist_backend
            configure(
                make_neighbor_list(
                    method, env.DEVICE, return_mode="edges", search=self._vesin_search
                )
            )
            return
        if self._neighbor_graph_method != "auto":
            raise ValueError(
                "neighbor_graph_method applies to PT SeZM/DPA4 models; "
                "use nlist_backend for this model."
            )
        if nlist_backend not in ("auto", "vesin", "nv", "native"):
            raise ValueError(
                f"Unknown nlist_backend '{nlist_backend}'; "
                "expected 'auto', 'vesin', 'nv', or 'native'."
            )

        # reason an external strategy cannot be used (None means it can)
        unsupported = None
        if self._has_spin:
            unsupported = "spin models"
        elif self._has_hessian:
            unsupported = "hessian models"
        elif self.modifier is not None:
            # the strategy path runs forward_common_lower directly, bypassing
            # ModelWrapper.forward (which applies the data modifier); fall back
            # to the native path so the modifier is still applied.
            unsupported = "models with a data modifier"
        elif self.model_type is not DeepPot:
            # _eval_lower_strategy reconstructs the backend output from the
            # forward_common_lower / communicate keys via _OUTDEF_DP2BACKEND,
            # which matches the model's own translation only for the energy
            # model (e.g. the polar fitting key is "polarizability" but the
            # backend output is "polar").  Restrict strategies to energy models
            # and fall back to native for the other fitting types.
            unsupported = "non-energy models"
        ase_provided = self.neighbor_list is not None

        if nlist_backend in ("vesin", "nv"):
            if unsupported is not None:
                raise ValueError(
                    f"nlist_backend='{nlist_backend}' is not supported for "
                    f"{unsupported}; use nlist_backend='native' (or 'auto')."
                )
            if ase_provided:
                raise ValueError(
                    f"nlist_backend='{nlist_backend}' conflicts with an "
                    "explicitly supplied ASE neighbor_list; pass only one."
                )
        self._nlist_builder = (
            make_neighbor_list(nlist_backend, env.DEVICE, search=self._vesin_search)
            if unsupported is None and not ase_provided
            else None
        )

    def get_rcut(self) -> float:
        """Get the cutoff radius of this model."""
        return self.rcut

    def get_ntypes(self) -> int:
        """Get the number of atom types of this model."""
        return len(self.type_map)

    def get_type_map(self) -> list[str]:
        """Get the type map (element name of the atom types) of this model."""
        return self.type_map

    def get_dim_fparam(self) -> int:
        """Get the number (dimension) of frame parameters of this DP."""
        return self.dp.model["Default"].get_dim_fparam()

    def get_dim_aparam(self) -> int:
        """Get the number (dimension) of atomic parameters of this DP."""
        return self.dp.model["Default"].get_dim_aparam()

    def has_default_fparam(self) -> bool:
        """Check if the model has default frame parameters."""
        try:
            return self.dp.model["Default"].has_default_fparam()
        except AttributeError:
            # for compatibility with old models
            return False

    def has_chg_spin_ebd(self) -> bool:
        """Check if the model has charge spin embedding."""
        try:
            return self.dp.model["Default"].has_chg_spin_ebd()
        except AttributeError:
            return False

    def has_default_chg_spin(self) -> bool:
        """Check if the model has default charge_spin values."""
        try:
            return self.dp.model["Default"].has_default_chg_spin()
        except AttributeError:
            return False

    def get_intensive(self) -> bool:
        return self.dp.model["Default"].get_intensive()

    def get_var_name(self) -> str:
        """Get the name of the property."""
        if hasattr(self.dp.model["Default"], "get_var_name") and callable(
            getattr(self.dp.model["Default"], "get_var_name")
        ):
            return self.dp.model["Default"].get_var_name()
        else:
            raise NotImplementedError

    @property
    def model_type(self) -> type[DeepEvalWrapper]:
        """Select a property by its fitting metadata before fixed output names."""
        model = self.dp.model["Default"]
        if get_property_var_name(model) is not None:
            return DeepProperty
        model_output_type = model.model_output_type()
        if "energy" in model_output_type:
            return DeepPot
        elif "dos" in model_output_type:
            return DeepDOS
        elif "dipole" in model_output_type:
            return DeepDipole
        elif "polar" in model_output_type or "polarizability" in model_output_type:
            return DeepPolar
        elif "global_polar" in model_output_type:
            return DeepGlobalPolar
        elif "wfc" in model_output_type:
            return DeepWFC
        elif "population" in model_output_type:
            return DeepPopulation
        elif "density" in model_output_type and self._model_has_grid(model):
            return DeepDensity
        else:
            raise RuntimeError("Unknown model type")

    @staticmethod
    def _model_has_grid(model: Any) -> bool:
        has_grid = getattr(model, "has_grid", None)
        try:
            return bool(has_grid()) if callable(has_grid) else False
        except AttributeError:
            return False

    def get_sel_type(self) -> list[int]:
        """Get the selected atom types of this model.

        Only atoms with selected atom types have atomic contribution
        to the result of the model.
        If returning an empty list, all atom types are selected.
        """
        return self.dp.model["Default"].get_sel_type()

    def get_numb_dos(self) -> int:
        """Get the number of DOS."""
        return self.dp.model["Default"].get_numb_dos()

    def get_task_dim(self) -> int:
        """Get the output dimension."""
        return self.dp.model["Default"].get_task_dim()

    def get_has_efield(self) -> bool:
        """Check if the model has efield."""
        return False

    def get_ntypes_spin(self) -> int:
        """Get the number of spin atom types of this model. Only used in old implement."""
        return 0

    def get_has_spin(self) -> bool:
        """Check if the model has spin atom types."""
        return self._has_spin

    def get_use_spin(self) -> list[bool]:
        """Get the per-type spin usage of this model."""
        if self._has_spin:
            model = self.dp.model["Default"]
            return model.spin.use_spin.tolist()
        return []

    def get_has_hessian(self) -> bool:
        """Check if the model has hessian."""
        return self._has_hessian

    def get_model_branch(self) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
        """Get the model branch information."""
        if "model_dict" in self.model_def_script:
            model_alias_dict, model_branch_dict = get_model_dict(
                self.model_def_script["model_dict"]
            )
            return model_alias_dict, model_branch_dict
        else:
            # single-task model
            return {"Default": "Default"}, {"Default": {"alias": [], "info": {}}}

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
        if "grid" in kwargs and kwargs["grid"] is not None:
            grid_input = np.ascontiguousarray(kwargs["grid"])
            # the directional neighbor list is dense in ngrid x nall, so the
            # batching size proxy must account for the grid extent, not just
            # the atom count
            ngrid = grid_input.size // (numb_test * 3)
            out = self._eval_func(
                self._eval_model_density, numb_test, max(natoms, ngrid)
            )(
                coords,
                cells,
                atom_types,
                grid_input,
                fparam,
                aparam,
                self._get_request_defs(atomic),
                charge_spin,
            )
            # _eval_model_density returns a 1-element tuple; execute_all unwraps
            # it when auto batching is enabled, but with auto_batch_size=False
            # the inner function is called directly and the tuple survives.
            # request_defs is ignored on this path: the density output is a
            # single fixed variable, so atomic=True returns the same dict as
            # atomic=False. Kept for signature parity with the other
            # _eval_model_* paths.
            if isinstance(out, tuple):
                (out,) = out
            return {"density": out}
        if "density" in self.output_def.var_defs and self._model_has_grid(
            self.dp.model["Default"]
        ):
            raise ValueError(
                "grid is required to evaluate a density model; "
                "pass grid=... with shape (nframes, ngrid, 3)"
            )
        request_defs = self._get_request_defs(atomic)
        if "spin" not in kwargs or kwargs["spin"] is None:
            out = self._eval_func(self._eval_model, numb_test, natoms)(
                coords, cells, atom_types, fparam, aparam, request_defs, charge_spin
            )
        else:
            out = self._eval_func(self._eval_model_spin, numb_test, natoms)(
                coords,
                cells,
                atom_types,
                np.ascontiguousarray(kwargs["spin"]),
                fparam,
                aparam,
                request_defs,
                charge_spin,
            )
        return self._named_outputs(request_defs, out)

    def _eval_model(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        fparam: np.ndarray | None,
        aparam: np.ndarray | None,
        request_defs: list[OutputVariableDef],
        charge_spin: np.ndarray | None,
    ) -> tuple[np.ndarray, ...]:
        model = self.dp.to(env.DEVICE)
        prec = NP_PRECISION_DICT[RESERVED_PRECISION_DICT[GLOBAL_PT_FLOAT_PRECISION]]

        nframes = coords.shape[0]
        if len(atom_types.shape) == 1:
            natoms = len(atom_types)
            atom_types = self._expande_atype(atom_types, nframes, False)
        else:
            natoms = len(atom_types[0])

        coord_input = torch.tensor(
            coords.reshape([nframes, natoms, 3]).astype(prec),
            dtype=GLOBAL_PT_FLOAT_PRECISION,
            device=env.DEVICE,
        )
        type_input = torch.tensor(
            atom_types.astype(NP_PRECISION_DICT[RESERVED_PRECISION_DICT[torch.long]]),
            dtype=torch.long,
            device=env.DEVICE,
        )
        box_input = self._vesin_search.upload_cells(
            cells, env.DEVICE, GLOBAL_PT_FLOAT_PRECISION
        )
        if fparam is not None:
            fparam_input = to_torch_tensor(
                fparam.reshape(nframes, self.get_dim_fparam())
            )
        else:
            fparam_input = None
        if aparam is not None:
            aparam_input = to_torch_tensor(
                aparam.reshape(nframes, natoms, self.get_dim_aparam())
            )
        else:
            aparam_input = None
        if charge_spin is not None:
            charge_spin_input = to_torch_tensor(charge_spin.reshape(nframes, 2))
        else:
            charge_spin_input = None
        do_atomic_virial = self._needs_atomic_virial(request_defs)
        if self._nlist_builder is not None:
            batch_output = self._eval_lower_strategy(
                coord_input,
                type_input,
                box_input,
                fparam_input,
                aparam_input,
                charge_spin_input,
                do_atomic_virial,
            )
        else:
            batch_output = model(
                coord_input,
                type_input,
                box=box_input,
                do_atomic_virial=do_atomic_virial,
                fparam=fparam_input,
                aparam=aparam_input,
                charge_spin=charge_spin_input,
            )
            if isinstance(batch_output, tuple):
                batch_output = batch_output[0]

        results = []
        for odef in request_defs:
            pt_name = self._OUTDEF_DP2BACKEND[odef.name]
            if pt_name in batch_output:
                shape = self._get_output_shape(odef, nframes, natoms)
                out = batch_output[pt_name].reshape(shape).detach().cpu().numpy()
                results.append(out)
            else:
                shape = self._get_output_shape(odef, nframes, natoms)
                results.append(
                    np.full(np.abs(shape), np.nan, dtype=prec)
                )  # this is kinda hacky
        return tuple(results)

    def _eval_lower_strategy(
        self,
        coord: torch.Tensor,
        atype: torch.Tensor,
        box: torch.Tensor | None,
        fparam: torch.Tensor | None,
        aparam: torch.Tensor | None,
        charge_spin: torch.Tensor | None,
        do_atomic_virial: bool,
    ) -> dict[str, torch.Tensor]:
        """Evaluate via the selected O(N) ``NeighborList`` strategy.

        Uses the selected O(N) builder (vesin or nv).  Models that declare the
        edge-vector contract consume it directly; other energy models keep the
        historical extended-coordinate contract and fold extended outputs back
        to local atoms.
        Returns a dict keyed by backend names, matching the normal ``model()``
        output so the caller's extraction is unchanged.
        """
        inner = self.dp.model["Default"]
        # Older scripted models predate this optional keyword. Omitting an
        # absent value preserves their schema without discarding supplied data.
        charge_spin_kwargs = {} if charge_spin is None else {"charge_spin": charge_spin}
        if self._uses_edge_schema:
            edge_schema = self._nlist_builder.build(
                coord,
                atype,
                box,
                self.rcut,
                list(inner.get_sel()),
                return_mode="edges",
            )
            predict = inner.forward_common_lower(
                edge_schema.coord,
                edge_schema.atype,
                edge_schema.edge_index,
                edge_schema.edge_vec,
                edge_schema.edge_scatter_index,
                edge_schema.edge_mask,
                fparam=fparam,
                aparam=aparam,
                **charge_spin_kwargs,
                input_prec=coord.dtype,
            )
        else:
            ext_coord, ext_atype, nlist, mapping = self._nlist_builder.build(
                coord,
                atype,
                box,
                self.rcut,
                list(inner.get_sel()),
            )
            model_lower = inner.forward_common_lower(
                ext_coord,
                ext_atype,
                nlist,
                mapping,
                fparam=fparam,
                aparam=aparam,
                do_atomic_virial=do_atomic_virial,
                **charge_spin_kwargs,
            )
            predict = communicate_extended_output(
                model_lower,
                self.output_def,
                mapping,
                do_atomic_virial=do_atomic_virial,
            )
        return {
            backend: predict[internal]
            for internal, backend in self._OUTDEF_DP2BACKEND.items()
            if predict.get(internal) is not None
        }

    def _eval_model_spin(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        spins: np.ndarray,
        fparam: np.ndarray | None,
        aparam: np.ndarray | None,
        request_defs: list[OutputVariableDef],
        charge_spin: np.ndarray | None,
    ) -> tuple[np.ndarray, ...]:
        model = self.dp.to(env.DEVICE)

        nframes = coords.shape[0]
        if len(atom_types.shape) == 1:
            natoms = len(atom_types)
            atom_types = self._expande_atype(atom_types, nframes, False)
        else:
            natoms = len(atom_types[0])

        coord_input = torch.tensor(
            coords.reshape([nframes, natoms, 3]),
            dtype=GLOBAL_PT_FLOAT_PRECISION,
            device=env.DEVICE,
        )
        type_input = torch.tensor(atom_types, dtype=torch.long, device=env.DEVICE)
        spin_input = torch.tensor(
            spins.reshape([nframes, natoms, 3]),
            dtype=GLOBAL_PT_FLOAT_PRECISION,
            device=env.DEVICE,
        )
        if cells is not None:
            box_input = torch.tensor(
                cells.reshape([nframes, 3, 3]),
                dtype=GLOBAL_PT_FLOAT_PRECISION,
                device=env.DEVICE,
            )
        else:
            box_input = None
        if fparam is not None:
            fparam_input = to_torch_tensor(
                fparam.reshape(nframes, self.get_dim_fparam())
            )
        else:
            fparam_input = None
        if aparam is not None:
            aparam_input = to_torch_tensor(
                aparam.reshape(nframes, natoms, self.get_dim_aparam())
            )
        else:
            aparam_input = None
        if charge_spin is not None:
            charge_spin_input = to_torch_tensor(charge_spin.reshape(nframes, 2))
        else:
            charge_spin_input = None

        do_atomic_virial = self._needs_atomic_virial(request_defs)
        batch_output = model(
            coord_input,
            type_input,
            spin=spin_input,
            box=box_input,
            do_atomic_virial=do_atomic_virial,
            fparam=fparam_input,
            aparam=aparam_input,
            charge_spin=charge_spin_input,
        )
        if isinstance(batch_output, tuple):
            batch_output = batch_output[0]

        results = []
        for odef in request_defs:
            pt_name = self._OUTDEF_DP2BACKEND[odef.name]
            if pt_name in batch_output:
                shape = self._get_output_shape(odef, nframes, natoms)
                out = batch_output[pt_name].reshape(shape).detach().cpu().numpy()
                results.append(out)
            else:
                shape = self._get_output_shape(odef, nframes, natoms)
                results.append(
                    np.full(
                        np.abs(shape),
                        np.nan,
                        dtype=NP_PRECISION_DICT[
                            RESERVED_PRECISION_DICT[GLOBAL_PT_FLOAT_PRECISION]
                        ],
                    )
                )  # this is kinda hacky
        return tuple(results)

    def _eval_model_density(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        grid: np.ndarray,
        fparam: np.ndarray | None,
        aparam: np.ndarray | None,
        request_defs: list[OutputVariableDef],
        charge_spin: np.ndarray | None,
    ) -> tuple[np.ndarray, ...]:
        model = self.dp.to(env.DEVICE)

        nframes = coords.shape[0]
        if len(atom_types.shape) == 1:
            natoms = len(atom_types)
            atom_types = self._expande_atype(atom_types, nframes, False)
        else:
            natoms = len(atom_types[0])

        coord_input = torch.tensor(
            coords.reshape([nframes, natoms, 3]),
            dtype=GLOBAL_PT_FLOAT_PRECISION,
            device=env.DEVICE,
        )
        type_input = torch.tensor(atom_types, dtype=torch.long, device=env.DEVICE)
        grid_input = torch.tensor(
            grid.reshape([nframes, -1, 3]),
            dtype=GLOBAL_PT_FLOAT_PRECISION,
            device=env.DEVICE,
        )
        ngrid = grid_input.shape[1]
        if cells is not None:
            box_input = torch.tensor(
                cells.reshape([nframes, 3, 3]),
                dtype=GLOBAL_PT_FLOAT_PRECISION,
                device=env.DEVICE,
            )
        else:
            box_input = None
        if fparam is not None:
            fparam_input = to_torch_tensor(
                fparam.reshape(nframes, self.get_dim_fparam())
            )
        else:
            fparam_input = None
        if aparam is not None:
            aparam_input = to_torch_tensor(
                aparam.reshape(nframes, natoms, self.get_dim_aparam())
            )
        else:
            aparam_input = None
        if charge_spin is not None:
            charge_spin_input = to_torch_tensor(charge_spin.reshape(nframes, 2))
        else:
            charge_spin_input = None

        do_atomic_virial = self._needs_atomic_virial(request_defs)
        batch_output = model(
            coord_input,
            type_input,
            grid=grid_input,
            box=box_input,
            do_atomic_virial=do_atomic_virial,
            fparam=fparam_input,
            aparam=aparam_input,
            charge_spin=charge_spin_input,
        )
        if isinstance(batch_output, tuple):
            batch_output = batch_output[0]

        results = []
        pt_name = "density"
        density_shape = [nframes, ngrid]
        out = batch_output[pt_name].reshape(density_shape).detach().cpu().numpy()
        results.append(out)
        return tuple(results)

    def eval_typeebd(self) -> np.ndarray:
        """Evaluate output of type embedding network by using this model.

        Returns
        -------
        np.ndarray
            The output of type embedding network. The shape is [ntypes, o_size] or [ntypes + 1, o_size],
            where ntypes is the number of types, and o_size is the number of nodes
            in the output layer. If there are multiple type embedding networks,
            these outputs will be concatenated along the second axis.

        Raises
        ------
        KeyError
            If the model does not enable type embedding.

        See Also
        --------
        deepmd.pt.model.network.network.TypeEmbedNetConsistent :
            The type embedding network.
        """
        out = []
        for mm in self.dp.model["Default"].modules():
            if (
                getattr(mm, "original_name", type(mm).__name__)
                == TypeEmbedNetConsistent.__name__
            ):
                out.append(mm(env.DEVICE))
        if not out:
            raise KeyError("The model has no type embedding networks.")
        typeebd = torch.cat(out, dim=1)
        return to_numpy_array(typeebd)

    def get_model_def_script(self) -> dict:
        """Get model definition script."""
        return self.model_def_script

    def graph_freezer(
        self, freeze_requested: bool
    ) -> Callable[[str], list[str]] | None:
        """Export the loaded SeZM branch through its portable model record."""
        model = self.get_model()
        if not isinstance(model, SeZMModel):
            return None

        from deepmd.pt.utils.serialization import (
            serialize_model,
        )
        from deepmd.pt_expt.infer.loader import (
            GraphFreezer,
        )

        record = serialize_model(model, self.input_param) if freeze_requested else {}
        return GraphFreezer(env.DEVICE, record, compress=False)

    def serialize(self) -> dict[str, Any]:
        model = self.dp.model["Default"]
        if hasattr(model, "serialize"):
            return model.serialize()

        from deepmd.pt.utils.serialization import (
            serialize_from_file,
        )

        return serialize_from_file(self.model_path)["model"]

    def get_model_size(self) -> dict:
        """Get model parameter count.

        Returns
        -------
        dict
            A dictionary containing the number of parameters in the model.
            The keys are 'descriptor', 'fitting_net', and 'total'.
        """
        params_dict = dict(self.dp.named_parameters())
        sum_param_des = sum(
            params_dict[k].numel() for k in params_dict.keys() if "descriptor" in k
        )
        sum_param_fit = sum(
            params_dict[k].numel()
            for k in params_dict.keys()
            if "fitting" in k and "_networks" not in k
        )
        return {
            "descriptor": sum_param_des,
            "fitting-net": sum_param_fit,
            "total": sum_param_des + sum_param_fit,
        }

    def get_observed_types(self) -> dict:
        """Get observed types (elements) of the model during data statistics.

        Returns
        -------
        dict
            A dictionary containing the information of observed type in the model:
            - 'type_num': the total number of observed types in this model.
            - 'observed_type': a list of the observed types in this model.
        """
        # Try metadata first (from model_def_script, already a dict)
        observed_type_list = self.model_def_script.get("info", {}).get("observed_type")
        if observed_type_list is not None:
            return {
                "type_num": len(observed_type_list),
                "observed_type": observed_type_list,
            }
        # Fallback: bias-based approach for old models
        observed_type_list = self.dp.model["Default"].get_observed_type_list()
        return {
            "type_num": len(observed_type_list),
            "observed_type": sort_element_type(observed_type_list),
        }

    def get_model(self) -> BaseModel:
        """Get the PyTorch model.

        Returns
        -------
        BaseModel
            The PyTorch model instance.
        """
        return self.dp.model["Default"]

    def _prepare_embedding(
        self, nframes: int, charge_spin: np.ndarray | None
    ) -> np.ndarray | None:
        if self._has_spin:
            raise NotImplementedError(
                "eval_embedding is not supported for spin models in the PyTorch backend."
            )
        if not hasattr(self.dp.model["Default"], "forward_embedding"):
            raise NotImplementedError(
                "eval_embedding requires a model frozen with forward_embedding "
                "support. Please re-freeze the model with a newer DeePMD-kit version."
            )
        return charge_spin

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
        model = self.dp.model["Default"]
        if not hasattr(model, "forward_embedding"):
            return self._eval_legacy_feature(
                coords,
                cells,
                atom_types,
                fparam,
                aparam,
                enable_hook=getattr(model, f"set_eval_{feature}_hook"),
                read_feature=getattr(model, f"eval_{feature}"),
                charge_spin=charge_spin,
                **kwargs,
            )
        outputs = self.eval_embedding(
            coords, cells, atom_types, fparam, aparam, charge_spin, dtype="native"
        )
        return outputs[0 if feature == "descriptor" else 1]

    def _eval_legacy_feature(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        fparam: np.ndarray | None,
        aparam: np.ndarray | None,
        *,
        enable_hook: Callable[[bool], None],
        read_feature: Callable[[], torch.Tensor],
        **kwargs: Any,
    ) -> np.ndarray:
        """Extract a cached descriptor or fitting feature from a legacy frozen model.

        Models frozen before ``forward_embedding`` expose these features only
        through a hook that caches them during a forward pass. The retry loop
        keeps the cache consistent when the auto batch size splits the forward
        and hits an out-of-memory condition.
        """
        while True:
            if self.auto_batch_size is not None:
                self.auto_batch_size.set_oom_retry_mode(True)
            enable_hook(True)
            retry = False
            try:
                self.eval(
                    coords,
                    cells,
                    atom_types,
                    atomic=False,
                    fparam=fparam,
                    aparam=aparam,
                    **kwargs,
                )
                feature = read_feature()
            except RetrySignal:
                retry = True
            finally:
                enable_hook(False)
                if self.auto_batch_size is not None:
                    self.auto_batch_size.set_oom_retry_mode(False)
            if not retry:
                return to_numpy_array(feature)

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
        self.dp.to(env.DEVICE)
        # A data modifier augments physical outputs after the model forward in
        # ModelWrapper. It does not define or transform descriptor/fitting
        # features, so embeddings are intentionally taken from the neural model.
        model = self.dp.model["Default"]
        prec = NP_PRECISION_DICT[RESERVED_PRECISION_DICT[GLOBAL_PT_FLOAT_PRECISION]]

        nframes = coords.shape[0]
        if len(atom_types.shape) == 1:
            natoms = len(atom_types)
            atom_types = self._expande_atype(atom_types, nframes, False)
        else:
            natoms = len(atom_types[0])

        coord_input = torch.tensor(
            coords.reshape([nframes, natoms, 3]).astype(prec),
            dtype=GLOBAL_PT_FLOAT_PRECISION,
            device=env.DEVICE,
        )
        type_input = torch.tensor(
            atom_types.astype(NP_PRECISION_DICT[RESERVED_PRECISION_DICT[torch.long]]),
            dtype=torch.long,
            device=env.DEVICE,
        )
        box_input = (
            torch.tensor(
                cells.reshape([nframes, 3, 3]).astype(prec),
                dtype=GLOBAL_PT_FLOAT_PRECISION,
                device=env.DEVICE,
            )
            if cells is not None
            else None
        )
        fparam_input = (
            to_torch_tensor(fparam.reshape(nframes, self.get_dim_fparam()))
            if fparam is not None
            else None
        )
        aparam_input = (
            to_torch_tensor(aparam.reshape(nframes, natoms, self.get_dim_aparam()))
            if aparam is not None
            else None
        )
        charge_spin_input = (
            to_torch_tensor(charge_spin.reshape(nframes, 2))
            if charge_spin is not None
            else None
        )
        out = model.forward_embedding(
            coord_input,
            type_input,
            box=box_input,
            fparam=fparam_input,
            aparam=aparam_input,
            charge_spin=charge_spin_input,
        )

        def cast_output(value: torch.Tensor) -> np.ndarray:
            value = value.detach()
            if dtype != "native":
                value = value.to(_EMBEDDING_DTYPE_TO_TORCH[dtype])
            return value.cpu().numpy()

        # Single output-precision boundary: the model produces embeddings in its
        # native precision, and this API chooses the emitted dtype.
        return (
            cast_output(out["descriptor"]),
            cast_output(out["atomic_feature"]),
            cast_output(out["structural_feature"]),
        )
