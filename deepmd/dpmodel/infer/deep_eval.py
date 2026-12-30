# SPDX-License-Identifier: LGPL-3.0-or-later
import json
from collections.abc import (
    Callable,
)
from typing import (
    TYPE_CHECKING,
    Any,
    Optional,
)

import numpy as np

from deepmd.dpmodel.array_api import (
    Array,
)
from deepmd.dpmodel.model.base_model import (
    BaseModel,
)
from deepmd.dpmodel.output_def import (
    ModelOutputDef,
    OutputVariableCategory,
    OutputVariableDef,
)
from deepmd.dpmodel.utils.batch_size import (
    AutoBatchSize,
)
from deepmd.dpmodel.utils.serialization import (
    load_dp_model,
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
from deepmd.utils.econf_embd import (
    sort_element_type,
)

if TYPE_CHECKING:
    import ase.neighborlist


class DeepEval(DeepEvalBackend):
    """NumPy backend implementation of DeepEval.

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
        The ASE neighbor list class to produce the neighbor list. If None, the
        neighbor list will be built natively in the model.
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
        **kwargs: Any,
    ) -> None:
        self.output_def = output_def
        self.model_path = model_file

        model_data = load_dp_model(model_file)
        self.dp = BaseModel.deserialize(model_data["model"])
        self.dp.model_def_script = json.dumps(model_data.get("model_def_script", {}))
        self.rcut = self.dp.get_rcut()
        self.type_map = self.dp.get_type_map()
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
        return self.rcut

    def get_ntypes(self) -> int:
        """Get the number of atom types of this model."""
        return len(self.type_map)

    def get_type_map(self) -> list[str]:
        """Get the type map (element name of the atom types) of this model."""
        return self.type_map

    def get_dim_fparam(self) -> int:
        """Get the number (dimension) of frame parameters of this DP."""
        return self.dp.get_dim_fparam()

    def get_dim_aparam(self) -> int:
        """Get the number (dimension) of atomic parameters of this DP."""
        return self.dp.get_dim_aparam()

    def has_default_fparam(self) -> bool:
        """Check if the model has default frame parameters."""
        return self.dp.has_default_fparam()

    def has_chg_spin_ebd(self) -> bool:
        """Check if the model has charge spin embedding."""
        return self.dp.has_chg_spin_ebd()

    def get_dim_chg_spin(self) -> int:
        """Get the dimension of charge_spin input."""
        return self.dp.get_dim_chg_spin()

    def has_default_chg_spin(self) -> bool:
        """Check if the model can evaluate with omitted ``charge_spin``.

        Single models rely on ``get_default_chg_spin() is not None``.
        Composite models such as ``LinearEnergyModel`` forward ``None`` to
        each child, so they can evaluate without explicit ``charge_spin``
        whenever every conditioned child has its own default fallback even if
        children do not share one agreed default.
        """
        model = getattr(self.dp, "backbone_model", self.dp)
        atomic_model = getattr(model, "atomic_model", None)
        if atomic_model is not None and hasattr(
            atomic_model, "has_default_chg_spin_fallback"
        ):
            return atomic_model.has_default_chg_spin_fallback()
        return self.dp.get_default_chg_spin() is not None

    @property
    def model_type(self) -> type["DeepEvalWrapper"]:
        """The evaluator of the model type."""
        model = self.get_model()
        model_output_type = model.model_output_type()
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
        elif self._get_property_var_name(model) in model_output_type:
            return DeepProperty
        else:
            raise RuntimeError("Unknown model type")

    def get_sel_type(self) -> list[int]:
        """Get the selected atom types of this model.

        Only atoms with selected atom types have atomic contribution
        to the result of the model.
        If returning an empty list, all atom types are selected.
        """
        return self.dp.get_sel_type()

    def get_numb_dos(self) -> int:
        """Get the number of DOS."""
        return self.dp.get_numb_dos()

    def get_has_efield(self) -> bool:
        """Check if the model has efield."""
        return False

    def get_has_spin(self) -> bool:
        """Check if the model has spin atom types."""
        return hasattr(self.dp, "spin")

    def get_use_spin(self) -> list[bool]:
        """Get the per-type spin usage of this model."""
        if hasattr(self.dp, "spin"):
            return self.dp.spin.use_spin.tolist()
        return []

    def get_ntypes_spin(self) -> int:
        """Get the number of spin atom types of this model."""
        return 0

    def eval(
        self,
        coords: Array,
        cells: Array | None,
        atom_types: Array,
        atomic: bool = False,
        fparam: Array | None = None,
        aparam: Array | None = None,
        **kwargs: Any,
    ) -> dict[str, Array]:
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
        # convert all of the input to numpy array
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
            copy_shared=False,
        )
        # The public evaluator accepts a superset of backend/model inputs (for
        # example ``efield`` is TensorFlow-only). Forward only the dpmodel
        # inputs understood here instead of leaking unrelated ``None`` values
        # into concrete model ``call`` signatures.
        model_kwargs = {}
        charge_spin = kwargs.get("charge_spin")
        if charge_spin is not None and self.has_chg_spin_ebd():
            dim_chg_spin = self.get_dim_chg_spin()
            charge_spin_arr = np.asarray(charge_spin, dtype=GLOBAL_NP_FLOAT_PRECISION)
            if dim_chg_spin > 0:
                # AutoBatchSize slices only 2D+ arrays along axis 0. Normalize
                # list or single-pair inputs before batching so each model call
                # receives the conditions matching its coordinate frames.
                charge_spin_arr = np.broadcast_to(
                    charge_spin_arr.reshape(-1, dim_chg_spin),
                    (numb_test, dim_chg_spin),
                )
            model_kwargs["charge_spin"] = charge_spin_arr
        if self.get_has_spin():
            spin = kwargs.get("spin")
            if spin is None:
                raise ValueError("spin must be provided when evaluating a spin model")
            spin = np.asarray(spin)
            expected_spin_size = numb_test * natoms * 3
            if spin.size != expected_spin_size:
                raise ValueError(
                    "spin must contain exactly "
                    f"{expected_spin_size} values for {numb_test} frame(s) and "
                    f"{natoms} atom(s), but received {spin.size}"
                )
            # AutoBatchSize slices only arrays with a frame axis. Normalize a
            # flattened public-API input before batching so each model call
            # receives the spins belonging to its coordinate frames.
            model_kwargs["spin"] = spin.reshape(numb_test, natoms, 3)
        request_defs = self._get_request_defs(atomic)
        out = self._eval_func(self._eval_model, numb_test, natoms)(
            coords,
            cells,
            atom_types,
            fparam,
            aparam,
            request_defs,
            **model_kwargs,
        )
        # ``AutoBatchSize.execute_all`` unwraps a single-output result out of
        # its tuple, which would make ``zip`` iterate over the array's frame
        # axis. Re-wrap so the request-def names line up (a single request def
        # arises for global-only DOS/property inference at atomic=False).
        if not isinstance(out, tuple):
            out = (out,)
        return dict(
            zip(
                [x.name for x in request_defs],
                out,
                strict=True,
            )
        )

    def _get_request_defs(self, atomic: bool) -> list[OutputVariableDef]:
        """Get the requested output definitions.

        When atomic is True, all output_def are requested.
        When atomic is False, only energy (tensor), force, and virial
        are requested.

        Parameters
        ----------
        atomic : bool
            Whether to request the atomic output.

        Returns
        -------
        list[OutputVariableDef]
            The requested output definitions.
        """
        if atomic:
            return list(self.output_def.var_defs.values())
        else:
            return [
                x
                for x in self.output_def.var_defs.values()
                if x.category
                in (
                    OutputVariableCategory.REDU,
                    OutputVariableCategory.DERV_R,
                    OutputVariableCategory.DERV_C_REDU,
                )
                # ``mask_mag`` is exported directly by spin graphs but does not
                # fit the category filter. Adding all OUT variables would also
                # request atom energy and the general atom mask at
                # ``atomic=False``, so keep this low-cost compatibility output
                # explicit instead of widening the category set.
                or x.name == "mask_mag"
            ]

    def _eval_func(self, inner_func: Callable, numb_test: int, natoms: int) -> Callable:
        """Wrapper method with auto batch size.

        Parameters
        ----------
        inner_func : Callable
            the method to be wrapped
        numb_test : int
            number of tests
        natoms : int
            number of atoms

        Returns
        -------
        Callable
            the wrapper
        """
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
        coords: Array,
        atom_types: Array,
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

    def _eval_model(
        self,
        coords: Array,
        cells: Array | None,
        atom_types: Array,
        fparam: Array | None,
        aparam: Array | None,
        request_defs: list[OutputVariableDef],
        **model_kwargs: Any,
    ) -> dict[str, Array]:
        model = self.dp

        nframes = coords.shape[0]
        if len(atom_types.shape) == 1:
            natoms = len(atom_types)
            atom_types = np.tile(atom_types, nframes).reshape(nframes, -1)
        else:
            natoms = len(atom_types[0])

        coord_input = coords.reshape([-1, natoms, 3])
        type_input = atom_types
        if cells is not None:
            box_input = cells.reshape([-1, 3, 3])
        else:
            box_input = None
        if fparam is not None:
            fparam_input = fparam.reshape(nframes, self.get_dim_fparam())
        else:
            fparam_input = None
        if aparam is not None:
            aparam_input = aparam.reshape(nframes, natoms, self.get_dim_aparam())
        else:
            aparam_input = None

        do_atomic_virial = any(
            x.category == OutputVariableCategory.DERV_C_REDU for x in request_defs
        )
        # Evaluator-owned arguments take precedence over extra model inputs so
        # callers cannot accidentally bypass normalization performed above.
        model_kwargs.update(
            box=box_input,
            fparam=fparam_input,
            aparam=aparam_input,
            do_atomic_virial=do_atomic_virial,
        )
        batch_output = model(coord_input, type_input, **model_kwargs)
        if isinstance(batch_output, tuple):
            batch_output = batch_output[0]

        results = []
        for odef in request_defs:
            dp_name = self._OUTDEF_DP2BACKEND[odef.name]
            if dp_name in batch_output:
                shape = self._get_output_shape(odef, nframes, natoms)
                if batch_output[dp_name] is not None:
                    out = batch_output[dp_name].reshape(shape)
                else:
                    out = np.full(shape, np.nan, dtype=GLOBAL_NP_FLOAT_PRECISION)
                results.append(out)
            else:
                shape = self._get_output_shape(odef, nframes, natoms)
                results.append(
                    np.full(np.abs(shape), np.nan, dtype=GLOBAL_NP_FLOAT_PRECISION)
                )  # this is kinda hacky
        return tuple(results)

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
            # Something wrong here?
            # return [nframes, *shape, natoms, 1]
            return [nframes, natoms, *odef.shape, 1]
        elif odef.category == OutputVariableCategory.DERV_R_DERV_R:
            # hessian
            return [nframes, 3 * natoms, 3 * natoms]
        else:
            raise RuntimeError("unknown category")

    def get_model_def_script(self) -> dict:
        """Get model definition script."""
        return json.loads(self.dp.get_model_def_script())

    def serialize(self) -> dict[str, Any]:
        model = self.dp
        return model.serialize()

    def get_observed_types(self) -> dict:
        """Get observed types (elements) of the model during data statistics.

        Returns
        -------
        dict
            A dictionary containing the information of observed type in the model:
            - 'type_num': the total number of observed types in this model.
            - 'observed_type': a list of the observed types in this model.
        """
        # Try metadata first (from model_def_script)
        model_def_script = self.get_model_def_script()
        observed_type_list = model_def_script.get("info", {}).get("observed_type")
        if observed_type_list is not None:
            return {
                "type_num": len(observed_type_list),
                "observed_type": observed_type_list,
            }
        # Fallback: bias-based approach for old models
        observed_type_list = self.dp.get_observed_type_list()
        return {
            "type_num": len(observed_type_list),
            "observed_type": sort_element_type(observed_type_list),
        }

    def get_model(self) -> "BaseModel":
        """Get the dpmodel BaseModel.

        Returns
        -------
        BaseModel
            The dpmodel BaseModel.
        """
        return self.dp
