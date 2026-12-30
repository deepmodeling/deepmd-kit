# SPDX-License-Identifier: LGPL-3.0-or-later
"""Portable model evaluation with NumPy and no Torch dependency."""

from __future__ import (
    annotations,
)

import json
from copy import (
    deepcopy,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from deepmd.config.branches import (
    CheckpointHead,
    resolve_checkpoint_head,
)
from deepmd.dpmodel.output_def import (
    check_deriv,
)
from deepmd.dpmodel.serialization import (
    deserialize_model,
    load_dp_model,
    model_constants,
)
from deepmd.evaluation.budget import (
    AutoBatchSize,
)
from deepmd.infer.frames import (
    frame_types,
)
from deepmd.infer.session.base import (
    ModelEvaluator,
)
from deepmd.infer.session.charge_state import (
    charge_states,
)
from deepmd.infer.session.inspection import (
    observed_types,
)

if TYPE_CHECKING:
    import ase.neighborlist

    from deepmd.dpmodel.array_api import (
        Array,
    )
    from deepmd.dpmodel.model.base_model import (
        BaseModel,
    )
    from deepmd.infer.frames import (
        InputVersions,
    )


class ReferenceSession(ModelEvaluator):
    """Evaluate a portable file or live NumPy model.

    Parameters
    ----------
    model_file : str or model
        A portable model file or NumPy model instance.
    auto_batch_size : bool or int or AutoBatchSize, default: True
        Host atom budget as in :class:`deepmd.infer.DeepEval`. The reference
        evaluator does not automatically grow the budget after a successful batch.
    neighbor_list : ase.neighborlist.NewPrimitiveNeighborList, optional
        Supply an ASE neighbor-list instance only when loading a portable
        file that supports bounded neighborhoods. Live NumPy models build
        their own lists.
    """

    def __init__(
        self,
        model_file: str | BaseModel,
        *,
        auto_batch_size: bool | int | AutoBatchSize = True,
        neighbor_list: ase.neighborlist.NewPrimitiveNeighborList | None = None,
        head: CheckpointHead = None,
    ) -> None:
        resolve_checkpoint_head(None, head)
        if isinstance(model_file, str):
            self.model_path = model_file
            model = deserialize_model(
                load_dp_model(model_file), external_neighbors=neighbor_list is not None
            )
        else:
            if neighbor_list is not None:
                raise ValueError("A live NumPy model builds its own neighbor list.")
            self.model_path = None
            model = deepcopy(model_file)
        self._model: BaseModel | None = model
        self.neighbor_list = neighbor_list
        self.output_def = model.model_output_def()
        self.metadata = model_constants(model)
        self._bind_interface(self.get_model_def_script())
        self.auto_batch_size = AutoBatchSize.from_option(auto_batch_size)

    def close(self) -> None:
        """Release the session's model and reference to the caller's search."""
        self._model = None
        self.neighbor_list = None

    def _supported_outputs(self) -> frozenset[str]:
        """NumPy reference evaluation computes non-derivative outputs only."""
        return frozenset(
            key for key, field in self.graph_outputs.items() if not check_deriv(field)
        )

    def _unavailable_outputs_error(
        self, missing: tuple[str, ...]
    ) -> NotImplementedError:
        """Explain that derivative outputs require a PyTorch session."""
        names = ", ".join(missing)
        available = ", ".join(
            key for key in self.graph_outputs if key in self._available_outputs
        )
        return NotImplementedError(
            f"NumPy reference evaluation does not compute {names}. "
            f"Available outputs are ({available}). "
            "Use a PyTorch checkpoint or exported program for derivatives."
        )

    def _validate_request(self, keys: tuple[str, ...], *, explicit: bool) -> None:
        """Reject explicit derivative requests while keeping shorthand placeholders."""
        if explicit:
            super()._validate_request(keys, explicit=explicit)

    def prepare_charge_spin(
        self, nframes: int, charge_spin: np.ndarray | None
    ) -> np.ndarray | None:
        """Broadcast a shared pair or pass one validated state per frame."""
        if charge_spin is None:
            if self.has_chg_spin_ebd() and not self.has_default_chg_spin():
                raise ValueError("The model requires charge_spin conditioning.")
            return None
        width = self.get_dim_chg_spin()
        if not width:
            raise ValueError("This model does not accept a charge_spin input.")
        states = charge_states(charge_spin, width)
        if len(states) not in (1, nframes):
            raise ValueError(
                f"Expected one shared charge_spin pair or {nframes} pairs, "
                f"got {len(states)}."
            )
        return np.broadcast_to(states, (nframes, width))

    def _eval_model(
        self,
        coords: Array,
        cells: Array | None,
        atom_types: Array,
        fparam: Array | None,
        aparam: Array | None,
        keys: tuple[str, ...],
        *,
        charge_spin: np.ndarray | None,
        spin: np.ndarray | None,
        versions: InputVersions,
        grid: np.ndarray | None,
    ) -> dict[str, np.ndarray]:
        """Pass only the optional inputs accepted by the selected reference model."""
        nframes, natoms = coords.shape[:2]
        conditions = {}
        if charge_spin is not None:
            conditions["charge_spin"] = charge_spin
        if spin is not None:
            conditions["spin"] = spin
        if grid is not None:
            conditions["grid"] = grid
        if self.neighbor_list is not None:
            conditions["neighbor_list"] = self.neighbor_list
        batch_output = self.get_model()(
            coords,
            frame_types(atom_types, nframes),
            box=cells,
            fparam=fparam,
            aparam=aparam,
            do_atomic_virial=self._requests_atomic_virial(keys),
            request=frozenset(keys),
            **conditions,
        )
        if isinstance(batch_output, tuple):
            batch_output = batch_output[0]

        return self._collect_outputs(
            batch_output,
            keys,
            nframes,
            natoms,
            ngrid=0 if grid is None else grid.shape[1],
        )

    def get_model_def_script(self) -> dict:
        """Return the recorded definition, or an empty mapping for a live model."""
        script = self.get_model().get_model_def_script()
        return json.loads(script) if script else {}

    def serialize(self) -> dict[str, Any]:
        """Return the NumPy model tree and its trained weights."""
        return self.get_model().serialize()

    def get_observed_types(self) -> dict:
        """Read recorded element coverage or the portable model's bias mask."""
        return observed_types(self.get_model_def_script(), self.get_model)

    def get_model(self) -> BaseModel:
        """Return the live NumPy model."""
        if self._model is None:
            raise RuntimeError("The inference session is closed.")
        return self._model
