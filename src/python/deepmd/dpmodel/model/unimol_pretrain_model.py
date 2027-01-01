# SPDX-License-Identifier: LGPL-3.0-or-later
"""Uni-Mol v1 self-supervised pretraining on complete molecules."""

import array_api_compat

from deepmd.dpmodel.array_api import (
    xp_check_all,
)
from deepmd.dpmodel.atomic_model import (
    DPUniMolAtomicModel,
)
from deepmd.dpmodel.computation import (
    Computation,
    DirectValues,
)
from deepmd.dpmodel.model.base_model import (
    BaseModel,
)
from deepmd.quantities import (
    QuantitySpec,
)
from deepmd.structures import (
    AtomicFrames,
)

from .dp_model import (
    DPModel,
)


class UniMolPretrainOutput:
    """Masked predictions on real atom rows and penalties on whole molecules."""

    output_kind = "unimol_pretrain"

    def _define_outputs(self) -> None:
        """Declare standardized distances, token logits and denoised positions."""
        self.responses = {}
        self.reference_columns = {}
        self.output_specs = {}
        for name, field in self.atomic_model.fitting_output_def().items():
            if name == "coord_update":
                spec = QuantitySpec(("atom", "xyz"), "Å")
            elif field.atomic:
                spec = QuantitySpec(("atom", *field.shape), "1")
            else:
                spec = QuantitySpec(tuple(field.shape), "1")
            self.output_specs[name] = spec

    def select_computation(
        self, direct_outputs: tuple[str, ...], features: tuple[str, ...]
    ) -> Computation:
        """Read each molecule once, without constructing a local neighborhood."""
        atomic = self.atomic_model
        rows = tuple(
            name for name in direct_outputs if self.output_specs[name].row_axis == 0
        )

        def compute(frames: AtomicFrames) -> DirectValues:
            if frames.pbc is True:
                raise ValueError("Uni-Mol requires nonperiodic molecules")
            if not isinstance(frames.pbc, bool):
                xp_check_all(~frames.pbc, "Uni-Mol requires nonperiodic molecules")
            if frames.slot_offsets is not None:
                raise ValueError("Uni-Mol requires padded molecular frames")
            types = frames.atom_types
            xp = array_api_compat.array_namespace(types)
            real = types >= 0
            values = DirectValues()
            values.outputs = atomic.forward_atomic(
                frames.positions,
                types,
                outputs=direct_outputs,
                features=values.features if features else None,
            )
            if rows:
                valid = atomic._exclude_atoms(real, xp.where(real, types, 0))
                for name in rows:
                    values.outputs[name] = xp.where(
                        valid[..., None], values.outputs[name], 0.0
                    )
                    values.output_validity[name] = valid
            if features:
                values.features["descriptor"] = xp.where(
                    real[..., None], values.features["descriptor"], 0.0
                )
                values.feature_validity["descriptor"] = real
            return values

        # The encoder evaluates both norm penalties in float32. A
        # single-precision Gaussian basis or distance also feeds each head.
        descriptor = atomic.descriptor
        single = (
            descriptor.single_precision_basis or descriptor.single_precision_distance
        )
        return Computation(
            compute,
            single_precision_outputs=frozenset(
                name
                for name in direct_outputs
                if single or name in ("x_norm", "delta_pair_norm")
            ),
            min_frame_size=atomic.min_frame_size(),
            max_frame_size=atomic.max_frame_size()
            if "pair_dist" in direct_outputs
            else None,
            deterministic=not getattr(self, "training", False),
            type_map=tuple(self.get_type_map()),
        )


@BaseModel.register("unimol_pretrain")
class UniMolPretrainModel(UniMolPretrainOutput, DPModel):
    """Predict masked elements, clean positions and standardized distances."""

    atomic_model_cls = DPUniMolAtomicModel
