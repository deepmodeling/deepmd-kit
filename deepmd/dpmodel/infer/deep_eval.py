# SPDX-License-Identifier: LGPL-3.0-or-later
import json
from typing import (
    TYPE_CHECKING,
    Any,
    Optional,
)

import numpy as np

from deepmd.config.branches import (
    CheckpointHead,
    resolve_checkpoint_head,
)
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
    graph_model,
    model_output_kind,
)
from deepmd.dpmodel.model.spin_model import (
    SpinModel,
)
from deepmd.dpmodel.output_def import (
    ModelOutputDef,
    OutputVariableDef,
)
from deepmd.dpmodel.serialization import (
    deserialize_model,
    load_dp_model,
)
from deepmd.infer.deep_eval import DeepEval as DeepEvalWrapper
from deepmd.infer.deep_eval import (
    ModelEvaluator,
)
from deepmd.infer.model_type import (
    evaluator_type,
)

if TYPE_CHECKING:
    import ase.neighborlist


class DeepEval(ModelEvaluator):
    """Evaluate a portable file or live NumPy model.

    Parameters
    ----------
    model_file : str or model
        A portable model file or NumPy model instance.
    output_def : ModelOutputDef, optional
        The requested outputs. The model supplies its own definition by default.
    *args : list
        Positional arguments.
    auto_batch_size : bool or int or AutomaticBatchSize, default: True
        If True, automatic batch size will be used. If int, it will be used
        as the initial batch size.
    neighbor_list : ase.neighborlist.NewPrimitiveNeighborList, optional
        Optional ASE candidate search for bounded neighborhoods. Models
        requiring every neighbor inside the cutoff build their own graphs.
    **kwargs : dict
        Keyword arguments.
    """

    def __init__(
        self,
        model_file: str | BaseModel | SpinModel,
        output_def: ModelOutputDef | None = None,
        *args: Any,
        auto_batch_size: bool | int | AutoBatchSize = True,
        neighbor_list: Optional["ase.neighborlist.NewPrimitiveNeighborList"] = None,
        head: CheckpointHead = None,
        **kwargs: Any,
    ) -> None:
        resolve_checkpoint_head(None, head)
        if isinstance(model_file, str):
            self.model_path = model_file
            self.dp = deserialize_model(
                load_dp_model(model_file), external_neighbors=neighbor_list is not None
            )
        else:
            if neighbor_list is not None:
                raise ValueError("A live NumPy model builds its own neighbor list.")
            self.model_path = None
            self.dp = model_file
        self.neighbor_list = neighbor_list
        self.output_def = (
            self.dp.model_output_def() if output_def is None else output_def
        )
        self._output_kind = model_output_kind(self.dp)
        # The model names its own fitted fields. Public tensor wrappers can
        # also request short names, such as polar for polarizability.
        self._output_keys = self._OUTPUT_KEYS | {
            name: key
            for name, (key, _) in self.output_def.public_keys(self._output_kind).items()
        }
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
        return evaluator_type(self._output_kind)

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

    def get_has_spin(self) -> bool:
        """Check whether the loaded model consumes spin vectors."""
        return self.dp.has_spin()

    def get_use_spin(self) -> list[bool]:
        """Get the per-type spin usage of this model."""
        if self.get_has_spin():
            return graph_model(self.dp).spin.use_spin.tolist()
        return []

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
            or a single pair shared by all frames. A grid model requires
            ``grid`` with shape (nframes, ngrid, 3).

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
        model_kwargs = {}
        grid = self._standard_grid(
            kwargs.get("grid"), numb_test, required=self.dp.has_grid()
        )
        if grid is not None:
            model_kwargs["grid"] = grid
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
        width = natoms if grid is None else natoms + grid.shape[1]
        out = self._eval_func(self._eval_model, numb_test, width)(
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

        coord_input = coords.reshape(nframes, natoms, 3)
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
        if self.neighbor_list is not None:
            model_kwargs["neighbor_list"] = self.neighbor_list
        batch_output = model(coord_input, type_input, **model_kwargs)
        if isinstance(batch_output, tuple):
            batch_output = batch_output[0]

        keys = tuple(self._output_keys[d.name] for d in request_defs)
        grid = model_kwargs.get("grid")
        return self._collect_outputs(
            batch_output,
            request_defs,
            keys,
            nframes,
            natoms,
            ngrid=0 if grid is None else grid.shape[1],
        )

    def get_model_def_script(self) -> dict:
        """Return the recorded definition, or an empty mapping for a live model."""
        script = self.dp.get_model_def_script()
        return json.loads(script) if script else {}

    def serialize(self) -> dict[str, Any]:
        """Return the NumPy model tree and its trained weights."""
        return self.dp.serialize()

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

    def get_model(self) -> BaseModel | SpinModel:
        """Return the live NumPy model."""
        return self.dp
