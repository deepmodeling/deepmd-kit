# SPDX-License-Identifier: LGPL-3.0-or-later
import json
from copy import (
    deepcopy,
)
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
from deepmd.dpmodel.model.base_model import (
    BaseModel,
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
    model_constants,
)
from deepmd.execution.batch_size import (
    AutoBatchSize,
)
from deepmd.infer.deep_eval import (
    ModelEvaluator,
)

if TYPE_CHECKING:
    import ase.neighborlist


class ReferenceSession(ModelEvaluator):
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
            self.dp = deepcopy(model_file)
        self.neighbor_list = neighbor_list
        self._model_output_def = self.dp.model_output_def()
        self.metadata = model_constants(self.dp)
        self._bind_interface(output_def)
        self.auto_batch_size = AutoBatchSize.from_option(auto_batch_size)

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
            width = self.get_dim_chg_spin()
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
        request_defs = self._get_request_defs(atomic, output=kwargs.get("_output"))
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
    ) -> tuple[np.ndarray, ...]:
        nframes, natoms = coords.shape[:2]
        model_kwargs.update(
            box=cells,
            fparam=fparam,
            aparam=aparam,
            do_atomic_virial=self._needs_atomic_virial(request_defs),
        )
        if self.neighbor_list is not None:
            model_kwargs["neighbor_list"] = self.neighbor_list
        batch_output = self.dp(
            coords, self._frame_types(atom_types, nframes), **model_kwargs
        )
        if isinstance(batch_output, tuple):
            batch_output = batch_output[0]

        keys = tuple(self._output_keys.get(d.name) for d in request_defs)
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
