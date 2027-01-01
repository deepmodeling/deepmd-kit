# SPDX-License-Identifier: LGPL-3.0-or-later
"""Atomic model for Uni-Mol v1 self-supervised pretraining."""

from typing import (
    Any,
)

from deepmd.dpmodel.array_api import (
    Array,
)
from deepmd.dpmodel.computation import (
    FeatureOutputs,
)
from deepmd.dpmodel.descriptor.unimol import (
    DescrptUniMol,
    gather_atom_rows,
)
from deepmd.dpmodel.fitting.unimol_pretrain import (
    UniMolPretrainFitting,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
)
from deepmd.execution.runtime.precision import (
    descriptor_amp_context,
)

from .base_atomic_model import (
    BaseAtomicModel,
)
from .dp_atomic_model import (
    DPAtomicModel,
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
        with descriptor_amp_context(self.descriptor):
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
        with descriptor_amp_context(self.descriptor):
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
