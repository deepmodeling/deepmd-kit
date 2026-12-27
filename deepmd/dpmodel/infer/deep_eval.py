# SPDX-License-Identifier: LGPL-3.0-or-later
import json
from typing import (
    TYPE_CHECKING,
    Any,
    Optional,
)

import numpy as np

from deepmd.config.charge_state import (
    validate_charge_states,
)
from deepmd.dpmodel.array_api import (
    Array,
)
from deepmd.dpmodel.elements.configuration import (
    sort_element_type,
)
from deepmd.dpmodel.infer.batch_size import (
    AutoBatchSize,
)
from deepmd.dpmodel.model.base_model import (
    BaseModel,
    model_output_kind,
)
from deepmd.dpmodel.model.make_model import (
    Model,
)
from deepmd.dpmodel.output_def import (
    ModelOutputDef,
    OutputVariableDef,
)
from deepmd.dpmodel.serialization import (
    load_dp_model,
)
from deepmd.infer.deep_eval import DeepEval as DeepEvalWrapper
from deepmd.infer.deep_eval import (
    DeepEvalBackend,
)
from deepmd.infer.model_type import (
    evaluator_type,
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
        Models requiring every neighbor within the cutoff construct their own
        graph and reject an external neighbor list.
    **kwargs : dict
        Keyword arguments.
    """

    _supports_late_output_def = True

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
        kind = model_data.get("lower_input_kind")
        if kind in ("graph", "dpa_canonical"):
            if neighbor_list is not None:
                raise ValueError(
                    "A model saved with a full cutoff graph cannot be combined "
                    "with an external neighbor_list."
                )
            # A wrapper can delegate attributes to a graph-capable backbone
            # while its own call still requires a bounded neighbor list.
            if not isinstance(self.dp, Model):
                raise ValueError(f"{type(self.dp).__name__} has no graph interface.")
            self.dp.neighbor_graph_method = self.dp._resolve_graph_method("dense")
        elif kind not in (None, "auto", "nlist"):
            raise ValueError(f"Unsupported lower_input_kind {kind!r}.")
        elif kind == "nlist" or neighbor_list is not None:
            self.dp.atomic_model.check_nlist_lower()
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
        """Whether the model uses charge and spin conditioning."""
        return self.dp.has_chg_spin_ebd()

    def has_default_chg_spin(self) -> bool:
        """Whether the model supplies a default charge state."""
        return self.dp.get_default_chg_spin() is not None

    @property
    def model_type(self) -> type["DeepEvalWrapper"]:
        """The evaluator of the model type."""
        return evaluator_type(model_output_kind(self.dp))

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
            ``charge_spin`` supplies one charge and multiplicity pair per frame
            or a single pair shared by all frames.

        Returns
        -------
        output_dict : dict
            The output of the evaluation. The keys are the names of the output
            variables, and the values are the corresponding output arrays.
        """
        coords, cells, atom_types, fparam, aparam, numb_test, natoms = (
            self._batch_inputs(
                coords, cells, atom_types, fparam, aparam, copy_shared=False
            )
        )
        # The public evaluator accepts a superset of backend/model inputs (for
        # example ``efield`` is TensorFlow-only). Forward only the dpmodel
        # inputs understood here instead of leaking unrelated ``None`` values
        # into concrete model ``call`` signatures.
        model_kwargs = {}
        charge_spin = kwargs.get("charge_spin")
        if charge_spin is not None:
            width = self.dp.get_dim_chg_spin()
            if not width:
                raise ValueError("This model does not accept a charge_spin input.")
            states = np.asarray(charge_spin, dtype=np.float64)
            validate_charge_states(states)
            if states.size not in (width, numb_test * width):
                raise ValueError(
                    f"Expected one shared charge_spin pair or {numb_test} pairs, "
                    f"got {states.size // width}."
                )
            model_kwargs["charge_spin"] = np.broadcast_to(
                states.reshape(-1, width), (numb_test, width)
            )
        elif self.has_chg_spin_ebd() and not self.has_default_chg_spin():
            raise ValueError("The model requires charge_spin conditioning.")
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
        return self._named_outputs(request_defs, out)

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
            atom_types = self._expande_atype(atom_types, nframes, False)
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

        do_atomic_virial = self._needs_atomic_virial(request_defs)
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

        keys = tuple(self._OUTDEF_DP2BACKEND[d.name] for d in request_defs)
        return self._collect_outputs(batch_output, request_defs, keys, nframes, natoms)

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
