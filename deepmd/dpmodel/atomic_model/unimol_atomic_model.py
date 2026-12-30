# SPDX-License-Identifier: LGPL-3.0-or-later
"""Atomic model for Uni-Mol v1 self-supervised pretraining."""

from typing import (
    Any,
)

from deepmd.dpmodel.array_api import (
    Array,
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

from .dp_atomic_model import (
    DPAtomicModel,
)


class DPUniMolAtomicModel(DPAtomicModel):
    r"""Uni-Mol pretraining, wired at token resolution.

    The heads read the two virtual tokens, pair channels and norm regularisers
    directly from the backbone. Only their outputs use the physical node axis.
    """

    def __init__(
        self, descriptor: Any, fitting: Any, type_map: list[str], **kwargs: Any
    ) -> None:
        if not isinstance(descriptor, DescrptUniMol):
            raise TypeError(
                "DPUniMolAtomicModel needs the unimol descriptor, which is the only "
                "one producing a Uni-Mol token sequence"
            )
        if not isinstance(fitting, UniMolPretrainFitting):
            raise TypeError("DPUniMolAtomicModel needs the unimol_pretrain fitting")
        # The objective compares against distances whose virtual tokens sit at
        # the origin, which is where upstream puts them and, once the transform
        # has centred a frame, where the clean centroid is. Under "centroid" the
        # descriptor instead places them at the centroid of the coordinates it
        # is handed -- the corrupted ones -- so the two virtual columns of every
        # corrupted row would be regressed against a label for a different
        # position, by about the size of the noise. Centring costs nothing here
        # because the transform always centres, so the only effect would be that
        # silent mismatch.
        if getattr(descriptor, "virtual_token_position", "origin") != "origin":
            raise ValueError(
                "unimol pretraining needs virtual_token_position='origin': the "
                "distance target places the virtual tokens at the origin, and "
                f"this descriptor places them at the "
                f"{descriptor.virtual_token_position}, so the two virtual "
                "columns would train against the wrong label. The corruption "
                "centres every frame, so 'origin' is the centroid anyway"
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
        nlist: Array,
        mapping: Array | None = None,
        fparam: Array | None = None,
        aparam: Array | None = None,
        comm_dict: dict | None = None,
        charge_spin: Array | None = None,
    ) -> dict[str, Array]:
        """Run the backbone and its heads at token resolution.

        Parameters
        ----------
        extended_coord
            nf x (nall x 3) coordinates; the descriptor rejects any frame that
            carries periodic images.
        extended_atype
            Element types with shape (nf, nall). Negative types mark padding.
        nlist
            Neighbor list with shape (nf, nloc, nnei). Only the local atom
            count is needed to reject periodic images.
        mapping, fparam, aparam, comm_dict, charge_spin
            Unused by this model.

        Returns
        -------
        dict
            The three head outputs plus the two norm regularisers.
        """
        del mapping, fparam, aparam, comm_dict, charge_spin
        with self._descriptor_amp_context(self.descriptor):
            backbone = self.descriptor.forward_tokens(
                extended_coord, extended_atype, nlist
            )
        return self._predict_atoms(backbone)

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
        embedding_output: str | None = None,
    ) -> dict[str, Array]:
        """Return one prediction per physical atom, retaining all token columns."""
        with self._descriptor_amp_context(self.descriptor):
            if embedding_output == "descriptor":
                features = self.descriptor(graph, atype, comm_dict=comm_dict)
                return {"descriptor": features.invariant}
            if embedding_output is not None:
                raise NotImplementedError(
                    "Uni-Mol pretraining heads have no shared fitting activation"
                )
            backbone = self.descriptor(
                graph, atype, comm_dict=comm_dict, return_tokens=True
            )
        return self._predict_atoms(backbone)

    def _predict_atoms(self, backbone: dict[str, Array]) -> dict[str, Array]:
        """Project the complete sequence before restoring physical atom rows."""
        return {
            name: gather_atom_rows(value, backbone["atom_rows"])
            for name, value in self.fitting_net(backbone).items()
        }

    def apply_out_stat(self, ret: dict[str, Array], atype: Array) -> dict[str, Array]:
        """Return the head outputs untouched.

        Self-supervised targets carry no per-element bias to add back: the
        element head predicts a distribution, and the coordinate and distance
        heads predict geometry the data already fixes.
        """
        del atype
        return ret
