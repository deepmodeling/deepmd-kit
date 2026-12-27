# SPDX-License-Identifier: LGPL-3.0-or-later
"""Full validation support for the TensorFlow 2 trainer."""

from __future__ import (
    annotations,
)

from contextlib import (
    contextmanager,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from deepmd.dpmodel.train.validation import (
    FullValidatorBase,
)
from deepmd.tf2.common import (
    to_tf_tensor,
)
from deepmd.tf2.env import (
    tf,
)
from deepmd.tf2.utils.auto_batch_size import (
    AutoBatchSize,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

    from deepmd.tf2.model.base_model import (
        BaseModel,
    )


class TF2FullValidator(FullValidatorBase):
    """Run full validation for a single-task TF2 energy model."""

    def __init__(
        self,
        *,
        validating_params: dict[str, Any],
        validation_data: Any,
        model: BaseModel,
        state_store: dict[str, Any],
        num_steps: int,
        rank: int,
        restart_training: bool,
        loss: Any = None,
        checkpoint_dir: Any = None,
    ) -> None:
        self.validation_data = validation_data
        self.model = model
        self.auto_batch_size = AutoBatchSize(silent=True)
        super().__init__(
            validating_params=validating_params,
            state_store=state_store,
            num_steps=num_steps,
            rank=rank,
            restart_training=restart_training,
            loss=loss,
            checkpoint_dir=checkpoint_dir,
            best_checkpoint_suffix=".tf2",
        )

    @contextmanager
    def evaluation_context(self) -> Iterator[None]:
        """Keep training-only descriptor augmentation out of eager validation."""
        descriptor = getattr(self.model.atomic_model, "descriptor", None)
        set_training = getattr(descriptor, "set_training_mode", None)
        if set_training is None:
            yield
            return
        training = descriptor._in_training_mode()
        set_training(False)
        try:
            yield
        finally:
            set_training(training)

    def _predict_outputs(
        self,
        *,
        coord: np.ndarray,
        atom_types: np.ndarray,
        box: np.ndarray | None,
        fparam: np.ndarray | None,
        aparam: np.ndarray | None,
        charge_spin: np.ndarray | None,
        include_atom_energy: bool = False,
        include_virial: bool,
        natoms: int,
        nframes: int,
    ) -> dict[str, np.ndarray]:
        """Collect frame outputs or the atomic contributions for weighted energy."""
        widths = self._prediction_widths(
            natoms,
            include_atom_energy=include_atom_energy,
            include_virial=include_virial,
        )

        def predict_batch(
            coord_batch: np.ndarray,
            atom_types_batch: np.ndarray,
            box_batch: np.ndarray | None,
            fparam_batch: np.ndarray | None,
            aparam_batch: np.ndarray | None,
            charge_spin_batch: np.ndarray | None,
        ) -> dict[str, np.ndarray]:
            batch_nframes = coord_batch.shape[0]
            model_output = self.model.call(
                tf.convert_to_tensor(
                    coord_batch.reshape(batch_nframes, -1), tf.float64
                ),
                tf.convert_to_tensor(atom_types_batch, tf.int32),
                box=tf.convert_to_tensor(
                    box_batch.reshape(batch_nframes, 9), tf.float64
                )
                if box_batch is not None
                else None,
                fparam=tf.convert_to_tensor(
                    fparam_batch.reshape(batch_nframes, self.model.get_dim_fparam()),
                    tf.float64,
                )
                if fparam_batch is not None
                else None,
                aparam=tf.convert_to_tensor(
                    aparam_batch.reshape(
                        batch_nframes, natoms, self.model.get_dim_aparam()
                    ),
                    tf.float64,
                )
                if aparam_batch is not None
                else None,
                charge_spin=tf.convert_to_tensor(charge_spin_batch, tf.float64)
                if charge_spin_batch is not None
                else None,
                do_atomic_virial=False,
            )
            if include_virial and "virial" not in model_output:
                raise KeyError(
                    "Full validation requested virial metrics, but model "
                    "output does not contain `virial`."
                )
            return {
                key: np.asarray(to_tf_tensor(model_output[key])).reshape(-1, width)
                for key, width in widths.items()
            }

        return self.auto_batch_size.execute_all(
            predict_batch,
            nframes,
            natoms,
            coord,
            atom_types,
            box,
            fparam,
            aparam,
            charge_spin,
        )
