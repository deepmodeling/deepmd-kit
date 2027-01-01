# SPDX-License-Identifier: LGPL-3.0-or-later
"""Token predictions and whole-molecule outputs for Uni-Mol v1 pretraining."""

from functools import (
    partial,
)
from typing import (
    Any,
)

import array_api_compat

from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.atomistic.quantities import (
    QuantitySpec,
)
from deepmd.dpmodel.composition.evaluation.computation import (
    Computation,
    DirectValues,
    FeatureOutputs,
)
from deepmd.dpmodel.composition.terms.learned import (
    DPAtomicModel,
)
from deepmd.dpmodel.composition.terms.site import (
    BaseAtomicModel,
)
from deepmd.dpmodel.descriptor.unimol.descriptor import (
    DescrptUniMol,
    gather_atom_rows,
)
from deepmd.dpmodel.fitting.heads.unimol_pretrain import (
    UniMolPretrainFitting,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
)
from deepmd.tensors.array_api import (
    Array,
    xp_check_all,
)


@BaseAtomicModel.register("unimol_pretrain")
class DPUniMolAtomicModel(DPAtomicModel):
    """Uni-Mol pretraining at token resolution.

    The heads read the two virtual tokens, pair channels and norm regularizers
    directly from the backbone. Only their outputs use the physical node axis.
    """

    def __init__(
        self, descriptor: Any, fitting: Any, type_map: list[str], **kwargs: Any
    ) -> None:
        if not isinstance(descriptor, DescrptUniMol):
            raise TypeError("Uni-Mol pretraining requires the unimol descriptor.")
        if not isinstance(fitting, UniMolPretrainFitting):
            raise TypeError("Uni-Mol pretraining requires the unimol_pretrain fitting.")
        # Coordinate noise can shift the centroid away from the target origin.
        if descriptor.virtual_token_position != "origin":
            raise ValueError(
                "Uni-Mol pretraining requires virtual_token_position='origin'. "
                "Distance targets use the clean frame origin, which can differ "
                "from the centroid after corruption."
            )
        if (
            fitting.lm_head is not None
            and fitting.dim_descrpt != descriptor.get_dim_out()
        ):
            raise ValueError(
                f"Uni-Mol token head expects dim_descrpt={descriptor.get_dim_out()}, "
                f"got {fitting.dim_descrpt}."
            )
        if (
            fitting.pair2coord_proj is not None or fitting.dist_head is not None
        ) and fitting.attention_heads != descriptor.get_dim_emb():
            raise ValueError(
                f"Uni-Mol pair heads require attention_heads={descriptor.get_dim_emb()} "
                f"to match encoder_attention_heads, got {fitting.attention_heads}."
            )
        super().__init__(descriptor, fitting, type_map, **kwargs)

    def max_frame_size(self) -> int | None:
        """The distance head reserves two columns for the virtual tokens."""
        if self.fitting_net.dist_head is None:
            return None
        return self.fitting_net.max_atoms

    def forward_atomic(
        self,
        extended_coord: Array,
        extended_atype: Array,
        nlist: Array | None = None,
        mapping: Array | None = None,
        fparam: Array | None = None,
        aparam: Array | None = None,
        comm_dict: dict | None = None,
        charge_spin: Array | None = None,
        *,
        outputs: tuple[str, ...] | None = None,
        features: dict[str, Array] | None = None,
    ) -> dict[str, Array]:
        """Run the backbone and its heads at token resolution.

        Parameters
        ----------
        extended_coord
            Coordinates with shape (nf, nall * 3). The descriptor rejects
            frames containing periodic images.
        extended_atype
            Element types with shape (nf, nall). Negative types mark padding.
        nlist
            Neighbor list with shape (nf, nloc, nnei). Only the local atom
            count is needed to reject periodic images.
        mapping, fparam, aparam, comm_dict, charge_spin
            Unused by this model.
        outputs
            Requested head outputs and penalties, or all if omitted.
        features
            Receives the descriptor in input atom order when requested.

        Returns
        -------
        dict
            The enabled head outputs and the two norm regularizers.
        """
        del mapping, fparam, aparam, comm_dict, charge_spin
        with self.descriptor.autocast(self.descriptor.training):
            backbone = self.descriptor.forward_tokens(
                extended_coord, extended_atype, nlist
            )
        if features is not None:
            features["descriptor"] = gather_atom_rows(
                backbone["node_ebd"][:, 1:-1], backbone["atom_rows"]
            )
        return self._predict_atoms(backbone, outputs)

    def forward_atomic_graph(
        self,
        graph: NeighborGraph,
        atype: Array,
        fparam: Array | None = None,
        aparam: Array | None = None,
        charge_spin: Array | None = None,
        spin: Array | None = None,
        comm_dict: dict | None = None,
        topologies: dict[str, Any] | None = None,
        node_mask: Array | None = None,
        feature_outputs: FeatureOutputs | None = None,
    ) -> dict[str, Array]:
        """Return one prediction per physical atom, retaining all token columns."""
        with self.descriptor.autocast(self.descriptor.training):
            if (
                feature_outputs is not None
                and feature_outputs.names == ("descriptor",)
                and feature_outputs.only
            ):
                features = self.descriptor(graph, atype, comm_dict=comm_dict)
                feature_outputs.values["descriptor"] = features.invariant
                return feature_outputs.values
            if feature_outputs is not None:
                raise NotImplementedError(
                    "Uni-Mol pretraining heads have no shared fitting activation"
                )
            backbone = self.descriptor(
                graph, atype, comm_dict=comm_dict, return_tokens=True
            )
        return self._predict_atoms(backbone)

    def _predict_atoms(
        self, backbone: dict[str, Array], outputs: tuple[str, ...] | None = None
    ) -> dict[str, Array]:
        """Restore atom rows without gathering the per-molecule penalties."""
        predictions = self.fitting_net(backbone, outputs=outputs)
        return {
            name: value
            if name in self._frame_outputs
            else gather_atom_rows(value, backbone["atom_rows"])
            for name, value in predictions.items()
        }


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

        # The encoder evaluates both norm penalties in float32. A
        # single-precision Gaussian basis or distance also feeds each head.
        descriptor = atomic.descriptor
        single = (
            descriptor.single_precision_basis or descriptor.single_precision_distance
        )
        return Computation(
            partial(self, outputs=direct_outputs, rows=rows, features=features),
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
            training_autocast=getattr(descriptor, "training", False)
            and descriptor.supports_autocast(),
            type_map=tuple(self.get_type_map()),
        )

    def forward(
        self,
        frames: AtomicFrames,
        *,
        outputs: tuple[str, ...],
        rows: tuple[str, ...],
        features: tuple[str, ...],
    ) -> DirectValues:
        """Evaluate the selected predictions on complete nonperiodic molecules."""
        atomic = self.atomic_model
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
            outputs=outputs,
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
