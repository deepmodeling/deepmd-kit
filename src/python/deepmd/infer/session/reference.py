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
from deepmd.dpmodel.serialization import (
    deserialize_model,
    load_dp_model,
    model_constants,
)
from deepmd.execution.runtime.budget import (
    AutoBatchSize,
)
from deepmd.infer.graph.frames import (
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
    from deepmd.dpmodel.model.spin_model import (
        SpinModel,
    )


class ReferenceSession(ModelEvaluator):
    """Evaluate a portable file or live NumPy model.

    Parameters
    ----------
    model_file : str or model
        A portable model file or NumPy model instance.
    auto_batch_size : bool or int or AutoBatchSize, default: True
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
        *,
        auto_batch_size: bool | int | AutoBatchSize = True,
        neighbor_list: ase.neighborlist.NewPrimitiveNeighborList | None = None,
        head: CheckpointHead = None,
        **kwargs: Any,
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
        self._model: BaseModel | SpinModel | None = model
        self.neighbor_list = neighbor_list
        self.output_def = model.model_output_def()
        self.metadata = model_constants(model)
        self._bind_interface()
        self.auto_batch_size = AutoBatchSize.from_option(auto_batch_size)

    def close(self) -> None:
        """Release the session's model and reference to the caller's search."""
        self._model = None
        self.neighbor_list = None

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
        versions: tuple[object | None, object | None] | None = None,
        **model_kwargs: Any,
    ) -> dict[str, np.ndarray]:
        nframes, natoms = coords.shape[:2]
        model_kwargs.update(
            box=cells,
            fparam=fparam,
            aparam=aparam,
            do_atomic_virial="atom_virial" in keys,
            request=frozenset(keys),
        )
        if self.neighbor_list is not None:
            model_kwargs["neighbor_list"] = self.neighbor_list
        batch_output = self.get_model()(
            coords, frame_types(atom_types, nframes), **model_kwargs
        )
        if isinstance(batch_output, tuple):
            batch_output = batch_output[0]

        grid = model_kwargs.get("grid")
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

    def get_model(self) -> BaseModel | SpinModel:
        """Return the live NumPy model."""
        if self._model is None:
            raise RuntimeError("The inference session is closed.")
        return self._model
